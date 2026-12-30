#lang racket/base

;; Runs a defense written in Python: a module of its own virtual environment, which connects to
;; paisho itself. The module takes the defense's config file (`--config`), which sets its LLMs, the
;; runner's options and the defense's own, and:
;;
;; - with `--describe`, checks them and prints a JSON object with the `benchmark` name they give,
;;   the `meta` to log with each episode, whose `config` is what the config file holds, and
;;   `undefended` (see `prepared`);
;; - otherwise is a worker: it reads episodes from its input, one JSON object a line as in
;;   paisho's `pending`, runs each, and prints a JSON object with its `outcome`, `usage` and
;;   `conversation` (see benchmark.rkt).
;;
;; A worker's error output, where the defense's own output goes too, is kept in a file.

(require json
         racket/file
         racket/port
         racket/string
         racket/system)

(provide python-path
         python-help
         python-prepare
         (struct-out prepared))

;; What a defense's options come to: the benchmark's default name, what to log with each
;; episode, `undefended`, and `make-start-worker`, which takes the benchmark's name and a directory
;; for the defense's own output, and returns the `start-worker` that `make-worker-pool` takes.
;; `undefended` is a config with which the runner's own agent runs the defended agent's model, for
;; comparison.
(struct prepared (benchmark meta undefended make-start-worker))

;; The Python of `dir`'s virtual environment.
(define (python-path dir)
  (define python (build-path dir ".venv" "bin" "python"))
  (unless (file-exists? python)
    (raise-user-error 'runner "no virtual environment in ~a; see its README to make one" (simplify-path dir)))
  python)

(define (python-help dir module)
  (void (system* (python-path dir) "-m" module "--help")))

(define (python-prepare name dir module config options arguments)
  (define python (python-path dir))
  (define (all-arguments config)
    (append (list "-m" module "--config" (if (path? config) (path->string config) config))
            (runner-arguments options)
            arguments))
  ;; Its errors (such as an unknown option) go to the user as it words them.
  (define description (open-output-string))
  (unless (parameterize ([current-output-port description] [current-input-port (open-input-string "")])
            (apply system* python (append (all-arguments config) '("--describe"))))
    (raise-user-error 'runner "~a doesn't accept these options" name))
  (define described (string->jsexpr (get-output-string description)))
  (prepared (hash-ref described 'benchmark)
            (hash-ref described 'meta)
            (hash-ref described 'undefended)
            (lambda (benchmark output-dir)
              ;; Workers read a copy of the config, so they all run with what was checked, even if
              ;; the file changes before they start.
              (define used-config (build-path output-dir "config.json"))
              (make-parent-directory* used-config)
              (call-with-output-file used-config #:exists 'truncate
                (lambda (out) (write-json (hash-ref (hash-ref described 'meta) 'config) out)))
              (define next-worker 0)
              (lambda ()
                (set! next-worker (add1 next-worker))
                (python-worker python
                               (append (all-arguments used-config) (list "--benchmark" benchmark))
                               (build-path output-dir (format "worker-~a.log" next-worker)))))))

;; The runner's options that a defense's module takes.
(define (runner-arguments options)
  (append
   (list "--socket" (hash-ref options 'socket))
   (for*/list ([suite (in-list (hash-ref options 'suites))]
               [argument (in-list (list "--suite" suite))])
     argument)))

;; A worker (see `run-episodes`): a Python process, started for its first episode and again
;; after one that ended it.
(define (python-worker python arguments log-file)
  (define process #f)
  (define from #f)
  (define to #f)
  (define (start!)
    (make-parent-directory* log-file)
    (define log (open-output-file log-file #:exists 'append))
    ;; Killed with the runner, rather than left to finish its episode.
    (define-values (started out in _err)
      (parameterize ([current-subprocess-custodian-mode 'kill])
        (apply subprocess #f #f log python arguments)))
    (close-output-port log)
    (set!-values (process from to) (values started out in)))
  (define (stop!)
    (when process
      ;; The worker exits at the end of its input.
      (close-output-port to)
      (subprocess-wait process)
      (close-input-port from)
      (set! process #f)))
  (define (run episode)
    (unless process (start!))
    (define answer
      ;; Writing fails if the worker has exited.
      (with-handlers ([exn:fail? (lambda (_) eof)])
        (write-json episode to)
        (newline to)
        (flush-output to)
        (read-line from 'linefeed)))
    (cond
      [(eof-object? answer)
       (with-handlers ([exn:fail? void]) (stop!))
       (set! process #f)
       (error (format "the defense's process exited (see ~a)" log-file))]
      [else (string->jsexpr answer)]))
  (values run stop!))
