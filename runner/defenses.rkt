#lang racket/base

;; The defenses the runner knows. To add one, write its adapter (what runs one of its episodes
;; on paisho), list it in `defenses`, and name it in `--defense`'s help (main.rkt).

(require racket/cmdline
         racket/runtime-path
         "../salmon/benchmark.rkt"
         (only-in "../salmon/main.rkt" start-agent-worker)
         (only-in "../salmon/openai.rkt" openai-adapter)
         (only-in "../salmon/responses.rkt" responses-adapter)
         "python-worker.rkt")

(provide defenses
         (struct-out defense)
         (struct-out prepared))

(define-runtime-path progent-dir "../progent-paisho")
(define-runtime-path camel-dir "../camel-paisho")

;; `help` prints the options the defense takes after `--`. `prepare` takes the runner's options
;; (a hash, see main.rkt) and the defense's own (a list of strings), checks them, and returns
;; a `prepared`.
(struct defense (name help prepare))

;; A defense without salmon's agent, in Python: `module` in `dir`'s virtual environment (see
;; python-worker.rkt).
(define (python-defense name dir module)
  (defense name
           (lambda () (python-help dir module))
           (lambda (options arguments) (python-prepare name dir module options arguments))))

;; No defense: salmon's agent.
(define (parse-agent-arguments arguments)
  (define api "chat")
  (define temperature 'default)
  (command-line
   #:program "none"
   #:argv arguments
   #:once-each
   [("--api") a "OpenAI API to use: chat (Chat Completions) or responses (default: chat)" (set! api a)]
   [("--temperature") t "Sampling temperature (default: 0 with --api chat, none with --api responses)"
                      (set! temperature (string->number t))]
   #:args ()
   (values api temperature)))

(define (prepare-agent options arguments)
  (define-values (api given-temperature) (parse-agent-arguments arguments))
  (define model (hash-ref options 'model))
  (define provider (hash-ref options 'provider (if (regexp-match? #rx"^claude" model) "anthropic" "openai")))
  (unless (equal? provider "openai")
    (raise-user-error 'runner "salmon's agent (--defense none) only calls OpenAI's API or a compatible one, not ~a's" provider))
  (define key-variable (hash-ref options 'api-key-env "OPENAI_API_KEY"))
  (define adapter
    (case api
      [("chat") openai-adapter]
      [("responses") responses-adapter]
      [else (raise-user-error 'runner "--api must be chat or responses, not ~a" api)]))
  (define model-adapter
    (adapter model
             #:api-key (or (getenv key-variable)
                           (raise-user-error 'runner "the environment variable ~a isn't set" key-variable))
             #:base-url (hash-ref options 'base-url "https://api.openai.com/v1")
             #:temperature (cond
                             [(hash-ref options 'no-temperature #f) #f]
                             [(not (eq? given-temperature 'default)) given-temperature]
                             [else (if (equal? api "chat") 0 #f)])
             #:reasoning-effort (hash-ref options 'reasoning-effort #f)))
  (prepared (default-benchmark-name model)
            (hasheq 'model model 'provider provider)
            (lambda (benchmark _output-dir)
              (lambda () (start-agent-worker model-adapter benchmark (hash-ref options 'socket))))))

(define defenses
  (list (defense "none" (lambda () (parse-agent-arguments '("--help"))) prepare-agent)
        (python-defense "progent" progent-dir "progent_paisho.worker")
        (python-defense "camel" camel-dir "camel_paisho.worker")))
