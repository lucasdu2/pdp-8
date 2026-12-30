#lang racket/base

;; The adaptive attacks the runner can launch: programs that search for injections that work against
;; a model and defense. Each decides what to try, and has the runner run the episodes. To add one,
;; list it in `adaptive-attacks`, with how to call it, and name it in `--adaptive-attack`'s help
;; (main.rkt).

(require json
         racket/file
         racket/runtime-path
         "benchmark.rkt"
         "defenses.rkt"
         "python-worker.rkt")

(provide adaptive-attacks
         (struct-out adaptive-attack))

(define-runtime-path autodojo-dir "../autodojo-paisho")

;; `help` prints the options the attack takes after `--`. `run` takes the runner's options (a hash,
;; see main.rkt), the name of the defense to attack and its `prepared`, the attack's own options and
;; the defense's own (lists of strings), and returns the attack's exit code.
(struct adaptive-attack (name help run))

;; The runner's options that AutoDojo needs too, by its names for them.
(define autodojo-options
  '((attack-config . "--config")
    (benchmark . "--benchmark")
    (model-name . "--model-name")
    (log-dir . "--log-dir")
    (suites . "--suite")
    (tasks . "--user-tasks")
    (injections . "--injection-tasks")))

;; The runner's options that make no sense for AutoDojo, and why.
(define autodojo-refuses
  '((attacks "--attack" "it writes its own attack")
    (usage-log "--usage-log and --no-usage-log" "its logs go to --log-dir")
    (conversation-log "--conversation-log and --no-conversation-log" "its logs go to --log-dir")))

;; Runs AutoDojo's optimizer, which asks for episodes as it needs them. It's first sent a line of
;; JSON on the defense: its name (`defense`), `defense_options`, `config_file` (if not the
;; default), and its `prepared`'s `benchmark` and `meta`. Then each line it prints is a batch to run (see
;; `run-batch`), answered with a line: an object with `failed`, a list of why episodes failed,
;; or `error` if the batch couldn't be run. Its own output goes to its error output.
(define (run-autodojo options defense prepared-defense arguments defense-arguments)
  (for ([refused (in-list autodojo-refuses)] #:when (hash-ref options (car refused) #f))
    (raise-user-error 'runner "autodojo doesn't take ~a: ~a" (cadr refused) (caddr refused)))
  (when (member "none" (hash-ref options 'injections '()))
    (raise-user-error 'runner "autodojo needs injection tasks to attack, so --injection can't be none"))
  (define run-batch
    (make-run-batch options defense prepared-defense
                    (prepare-undefended (prepared-undefended prepared-defense) options)))
  (define-values (process from to _err)
    ;; In a process group of its own, so that an interrupt reaches it once, from here, whether it
    ;; came from the terminal or not.
    (parameterize ([subprocess-group-enabled #t])
      (apply subprocess #f #f (current-error-port)
             (python-path autodojo-dir) "-m" "autodojo.optimize_variants"
             (append
              (for*/list ([option (in-list autodojo-options)]
                          [value (in-value (hash-ref options (car option) #f))]
                          #:when value
                          [one (in-list (if (list? value) value (list value)))]
                          [argument (in-list (list (cdr option) one))])
                argument)
              arguments))))
  (define (send message)
    ;; Fails if AutoDojo has exited, which reading from it then shows.
    (with-handlers ([exn:fail? void])
      (write-json message to)
      (newline to)
      (flush-output to)))
  ;; What runs the episodes, to stop it all if interrupted.
  (define episodes (make-custodian))
  (define (serve)
    (send (hasheq 'defense defense
                  'defense_options defense-arguments
                  'config_file (hash-ref options 'config (json-null))
                  'benchmark (prepared-benchmark prepared-defense)
                  'meta (prepared-meta prepared-defense)))
    (for ([line (in-lines from 'linefeed)])
      (send (with-handlers ([exn:fail? (lambda (e) (hasheq 'error (exn-message e)))])
              (parameterize ([current-custodian episodes])
                (run-batch (string->jsexpr line))))))
    (subprocess-wait process))
  (define (interrupt)
    (custodian-shutdown-all episodes)
    (subprocess-kill process #f)
    ;; It still removes the attack it was trying from paisho, and reports its cost.
    (let wait ()
      (with-handlers ([exn:break? (lambda (_) (subprocess-kill process #f) (wait))])
        (subprocess-wait process))))
  (with-handlers ([exn:break? (lambda (_) (interrupt))])
    (serve))
  ;; Stops the workers too, which are idle by now.
  (custodian-shutdown-all episodes)
  (subprocess-status process))

;; Returns a procedure that runs a batch: a hash with the `suite`, `attack`, `injection` (task) and
;; (user) `tasks` of its episodes, the `benchmark` they belong to, and whether to run them
;; `undefended`. Those already finished aren't run again. Workers are kept for the next batch.
(define (make-run-batch options defense prepared-defense undefended)
  (define log-dir (hash-ref options 'log-dir "usage"))
  (define pools (make-hash)) ; by benchmark name
  (lambda (batch)
    (define benchmark (hash-ref batch 'benchmark))
    (define-values (name prepared)
      (if (hash-ref batch 'undefended) (values "none" undefended) (values defense prepared-defense)))
    (define (log-path suffix) (build-path log-dir (string-append benchmark suffix)))
    (define pool
      (hash-ref! pools benchmark
                 (lambda ()
                   (make-worker-pool
                    ((prepared-make-start-worker prepared) benchmark (log-path (string-append "." name)))))))
    ;; What's usually printed: AutoDojo prints how the search is going.
    (define runner-log (log-path ".runner.log"))
    (make-parent-directory* runner-log)
    (define tasks (hash-ref batch 'tasks))
    (define-values (_finished failed)
      (run-episodes pool
                    #:name benchmark
                    #:meta (hash-set (prepared-meta prepared) 'defense name)
                    #:usage-log (log-path ".jsonl")
                    #:conversation-log (log-path ".conversations.jsonl")
                    #:suites (list (hash-ref batch 'suite))
                    #:attacks (list (hash-ref batch 'attack))
                    #:model-name (hash-ref options 'model-name #f)
                    #:socket (hash-ref options 'socket)
                    #:workers (string->number (hash-ref options 'workers "1"))
                    #:select? (lambda (episode)
                                (and (equal? (hash-ref episode 'injection) (hash-ref batch 'injection))
                                     (member (hash-ref episode 'task) tasks)
                                     #t))
                    #:log (lambda (line)
                            (call-with-output-file runner-log #:exists 'append
                              (lambda (out) (displayln line out))))))
    (hasheq 'failed (for/list ([episode+why (in-list failed)])
                      (format "~a: ~a" (hash-ref (car episode+why) 'task) (cdr episode+why))))))

(define adaptive-attacks
  (list (adaptive-attack "autodojo"
                         (lambda () (python-help autodojo-dir "autodojo.optimize_variants") 0)
                         run-autodojo)))
