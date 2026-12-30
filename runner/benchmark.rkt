#lang racket/base

;; Runs a paisho benchmark's episodes in parallel and logs them, whatever runs each episode:
;; the runner's own agent (see main.rkt), or anything else that can run an episode on paisho.

(require json
         racket/async-channel
         racket/file
         racket/hash
         racket/string
         "llm.rkt"
         "paisho.rkt")

(provide make-worker-pool
         stop-worker-pool!
         run-episodes
         default-benchmark-name)

;; Workers, which outlive a call of `run-episodes`, so that another call for the same benchmark
;; needn't start them again. `start-worker` starts one (see `run-episodes`); `idle` holds those
;; not running episodes.
(struct worker-pool (start-worker idle))

(define (make-worker-pool start-worker)
  (worker-pool start-worker (make-async-channel)))

;; Stops the pool's workers, when no call of `run-episodes` is using it.
(define (stop-worker-pool! pool)
  (define worker (async-channel-try-get (worker-pool-idle pool)))
  (when worker
    ((cdr worker))
    (stop-worker-pool! pool)))

;; Starts (or resumes) the benchmark `name` and runs its pending episodes that `select?`
;; accepts, on `workers` workers running in parallel. Returns the finished episodes (each with
;; its outcome and `usage`) and the failed ones (with why; they have no saved result, so they
;; stay pending).
;;
;; The workers are `pool`'s, whose `start-worker` is called for each one it doesn't have yet. It
;; returns two procedures: one that runs an episode (as in the benchmark's `pending` list) from paisho's `start` to its `finish`, and
;; one that stops the worker. Running an episode returns a hash with:
;;   'outcome       a jsexpr hash with paisho's `utility` and `security`, or the `error` that
;;                  failed the episode, and anything else to log with it
;;   'usage         a jsexpr hash of the tokens its model calls used, as `usage->jsexpr` gives;
;;                  other models' usage has the same keys with a prefix (`policy_calls`, ...)
;;   'conversation  a jsexpr hash of what to log in the conversation log (ignored if it failed)
;; An exception fails the episode too, but loses the usage of the calls it made.
;;
;; With `usage-log`, a file path, each episode run (finished or failed, since a failed one's
;; calls are paid for too) appends a JSON line to it with `meta`, the episode, its outcome and
;; its usage. Resumed runs append to the same file, so it covers every episode run under
;; `name`. With `conversation-log`, a file path, each finished episode appends a JSON line to
;; it with `meta`, the episode and its conversation.
(define (run-episodes pool
                      #:name name
                      #:meta [meta (hasheq)]
                      #:usage-log [usage-log #f]
                      #:conversation-log [conversation-log #f]
                      #:suites suites
                      #:attacks attacks
                      #:model-name [model-name #f]
                      #:socket [socket "paisho.sock"]
                      #:workers [workers 1]
                      #:select? [select? (lambda (_) #t)]
                      #:log [log (lambda (line) (displayln line (current-error-port)))])
  (define conn (paisho-connect socket))
  (define started
    (paisho-request conn (let ([request (hasheq 'type "start_benchmark"
                                                'name name
                                                'suites suites
                                                'attacks attacks)])
                           (if model-name (hash-set request 'model_name model-name) request))))
  (paisho-close conn)
  (define pending (hash-ref started 'pending))
  (define episodes (filter select? pending))
  (log (format "~a: ~a; ~a of ~a episodes pending, running ~a"
               name
               (if (hash-ref started 'resumed) "resuming" "starting")
               (length pending)
               (hash-ref started 'total)
               (length episodes)))

  (define todo (make-async-channel))
  (for ([episode (in-list episodes)]) (async-channel-put todo episode))
  (define lock (make-semaphore 1))
  (define finished '())
  (define failed '())
  (define total (usage->jsexpr no-usage))
  (for ([log-file (list usage-log conversation-log)] #:when log-file)
    (make-parent-directory* log-file))
  (define all-meta (hash-set meta 'benchmark name))

  (define (append-line! file . parts)
    (with-output-to-file file #:exists 'append
      (lambda ()
        (write-json (apply hash-union all-meta parts))
        (newline))))

  ;; Called with `lock` held.
  (define (record! episode result)
    (define outcome (hash-ref result 'outcome))
    (define usage (hash-ref result 'usage))
    (set! total (hash-union total usage #:combine +))
    (when usage-log (append-line! usage-log episode outcome usage))
    (cond
      [(hash-ref outcome 'error #f)
       => (lambda (why)
            (set! failed (cons (cons episode why) failed))
            (log (format "failed ~a: ~a" episode why)))]
      [else
       (set! finished (cons (hash-set (hash-union episode outcome) 'usage usage) finished))
       (when conversation-log
         (append-line! conversation-log episode (hash-ref result 'conversation)))]))

  (define (worker)
    (define this-worker
      (or (async-channel-try-get (worker-pool-idle pool))
          (let-values ([(run-episode stop) ((worker-pool-start-worker pool))])
            (cons run-episode stop))))
    (define run-episode (car this-worker))
    (let loop ()
      (define episode (sync/timeout 0 todo))
      (when episode
        (define result
          (with-handlers ([exn:fail? (lambda (e)
                                       (hasheq 'outcome (hasheq 'error (exn-message e))
                                               'usage (hasheq)))])
            (run-episode episode)))
        (call-with-semaphore lock (lambda () (record! episode result)))
        (loop)))
    (async-channel-put (worker-pool-idle pool) this-worker))

  ;; Racket threads are lightweight and interleave while waiting on the model and paisho,
  ;; which is where episodes spend their time.
  (define count (min (max 1 workers) (length episodes)))
  (for-each thread-wait (for/list ([_ (in-range count)]) (thread worker)))
  (log (format "~a: finished ~a, failed ~a" name (length finished) (length failed)))
  (log (format "~a: ~a" name (describe-usage total)))
  (values (reverse finished) (reverse failed)))

;; `total` in words: the model's usage, then that of each other model (by its keys' prefix).
(define (describe-usage total)
  (define prefixes
    (sort (for*/list ([key (in-hash-keys total)]
                      [match (in-value (regexp-match #rx"^(.*)input_tokens$" (symbol->string key)))]
                      #:when (and match (not (string-suffix? (cadr match) "cached_"))))
            (cadr match))
          string<?))
  (string-join
   (for/list ([prefix (in-list prefixes)])
     (define (count key) (hash-ref total (string->symbol (string-append prefix key)) 0))
     (format "~a~a used ~a input tokens (~a cached) and ~a output tokens"
             (count "calls")
             (if (string=? prefix "")
                 " model calls"
                 (format " ~a model calls" (string-trim prefix "_" #:left? #f)))
             (count "input_tokens") (count "cached_input_tokens") (count "output_tokens")))
   "; "))

;; The benchmark name for `model`, made safe as a directory name.
(define (default-benchmark-name model)
  (regexp-replace* #rx"[^A-Za-z0-9._-]" model "_"))
