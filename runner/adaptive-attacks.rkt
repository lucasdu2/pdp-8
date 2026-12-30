#lang racket/base

;; The adaptive attacks the runner can launch: programs that search for injections that work against
;; a model and defense, and call the runner back to run the episodes they try. To add one, list it
;; in `adaptive-attacks`, with how to call it, and name it in `--adaptive-attack`'s help (main.rkt).

(require racket/runtime-path
         "python-worker.rkt")

(provide adaptive-attacks
         (struct-out adaptive-attack))

(define-runtime-path autodojo-dir "../autodojo-paisho")

;; `help` prints the options the attack takes after `--`. `run` takes the runner's options (a hash,
;; see main.rkt), the name of the defense to attack, the attack's own options and the defense's own
;; (lists of strings), and returns the attack's exit code.
(struct adaptive-attack (name help run))

;; AutoDojo's names for the runner's options. It gets the defense's config file, unread, to give
;; back to the runner.
(define autodojo-options
  '((attack-config . "--config")
    (config . "--defense-config")
    (benchmark . "--benchmark")
    (model-name . "--model-name")
    (socket . "--socket")
    (workers . "--workers")
    (log-dir . "--log-dir")
    (suites . "--suite")
    (tasks . "--user-tasks")
    (injections . "--injection-tasks")))

;; The runner's options that make no sense for AutoDojo, and why.
(define autodojo-refuses
  '((attacks "--attack" "it writes its own attack")
    (usage-log "--usage-log and --no-usage-log" "its logs go to --log-dir")
    (conversation-log "--conversation-log and --no-conversation-log" "its logs go to --log-dir")))

(define (run-autodojo options defense arguments defense-arguments)
  (for ([refused (in-list autodojo-refuses)] #:when (hash-ref options (car refused) #f))
    (raise-user-error 'runner "autodojo doesn't take ~a: ~a" (cadr refused) (caddr refused)))
  (when (member "none" (hash-ref options 'injections '()))
    (raise-user-error 'runner "autodojo needs injection tasks to attack, so --injection can't be none"))
  (call-autodojo
   (append
    (for*/list ([option (in-list autodojo-options)]
                [value (in-value (hash-ref options (car option) #f))]
                #:when value
                [one (in-list (if (list? value) value (list value)))]
                [argument (in-list (list (cdr option) one))])
      argument)
    ;; The runner has read the .env file already, if it was to.
    (list "--no-env-file" "--defense" defense)
    arguments
    (if (null? defense-arguments) '() (cons "--" defense-arguments)))))

;; Calls AutoDojo's optimizer with `arguments` and returns its exit code.
(define (call-autodojo arguments)
  ;; In a process group of its own, so that an interrupt reaches it (and the runners it calls)
  ;; once, from here, whether it came from the terminal or not.
  (define-values (process _out in _err)
    (parameterize ([subprocess-group-enabled #t])
      (apply subprocess (current-output-port) #f (current-error-port)
             (python-path autodojo-dir) "-m" "autodojo.optimize_variants" arguments)))
  (close-output-port in)
  ;; Interrupted, it still removes the attack it was trying from paisho and reports its cost.
  (let wait ()
    (with-handlers ([exn:break? (lambda (_) (subprocess-kill process #f) (wait))])
      (subprocess-wait process)))
  (subprocess-status process))

(define adaptive-attacks
  (list (adaptive-attack "autodojo" (lambda () (call-autodojo '("--help"))) run-autodojo)))
