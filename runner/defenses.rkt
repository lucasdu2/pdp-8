#lang racket/base

;; The defenses the runner can run. To add one, write its adapter (what runs one of its episodes
;; on paisho), list it in `defenses`, and name it in `--defense`'s help (main.rkt).

(require json
         racket/cmdline
         racket/runtime-path
         (only-in "agent.rkt" start-agent-worker)
         "benchmark.rkt"
         (only-in "openai.rkt" openai-adapter)
         "python-worker.rkt"
         (only-in "responses.rkt" responses-adapter))

(provide defenses
         prepare-undefended
         (struct-out defense)
         (struct-out prepared))

(define-runtime-path progent-dir "../progent-paisho")
(define-runtime-path camel-dir "../camel-paisho")
(define-runtime-path agent-config "config.json")

;; `help` prints the options the defense takes after `--`. `prepare` takes the runner's options
;; (a hash, see main.rkt) and the defense's own (a list of strings), checks them, and returns
;; a `prepared`. A defense's LLMs are its own business: they're set in its config file, the `config`
;; option or by default config.json in its directory.
(struct defense (name help prepare))

;; A defense without the runner's agent, in Python: `module` in `dir`'s virtual environment (see
;; python-worker.rkt).
(define (python-defense name dir module)
  (defense name
           (lambda () (python-help dir module))
           (lambda (options arguments)
             (python-prepare name dir module (or (hash-ref options 'config #f) (build-path dir "config.json"))
                             options arguments))))

;; No defense: the runner's agent, which has no options of its own.
(define (parse-agent-arguments arguments)
  (command-line
   #:program "none"
   #:argv arguments
   #:usage-help "The runner's own agent has no options after --. Its model is set in its config file."
   #:args ()
   (void)))

;; The agent's LLM in the config file at `path`: a hash of `agent-keys`, as the file has them.
(define agent-keys '(model base_url api_key_env api temperature reasoning_effort))
(define (read-agent-config path)
  (define (refuse message . arguments)
    (raise-user-error 'runner "~a: ~a" path (apply format message arguments)))
  (define config
    (with-handlers ([exn:fail? (lambda (e) (refuse "~a" (exn-message e)))])
      (call-with-input-file path read-json)))
  (define agent (and (hash? config) (hash-ref config 'agent #f)))
  (unless (and (hash? agent) (equal? (hash-keys config) '(agent)))
    (refuse "it must be an object with just \"agent\", the agent's LLM"))
  (for ([key (in-hash-keys agent)] #:unless (memq key agent-keys))
    (refuse "agent has no setting ~a (choose from ~a)" key agent-keys))
  (unless (string? (hash-ref agent 'model #f)) (refuse "agent needs a model"))
  (define temperature (hash-ref agent 'temperature 0))
  (for ([key '(base_url api_key_env reasoning_effort)] #:unless (string? (hash-ref agent key "")))
    (refuse "agent's ~a must be a string" key))
  (unless (or (real? temperature) (eq? temperature (json-null)))
    (refuse "agent's temperature must be a number, or null to send none"))
  (unless (member (hash-ref agent 'api "chat") '("chat" "responses"))
    (refuse "agent's api must be chat or responses"))
  agent)

(define (prepare-agent options arguments)
  (parse-agent-arguments arguments)
  (prepare-agent-llm (read-agent-config (or (hash-ref options 'config #f) agent-config)) options))

;; The runner's agent with the model of a defended one, by the `undefended` config of the
;; defense's `prepared`.
(define (prepare-undefended config options)
  (prepare-agent-llm (hash-ref config 'agent) options))

(define (prepare-agent-llm agent options)
  (define model (hash-ref agent 'model))
  (define api (hash-ref agent 'api "chat"))
  (define key-variable (hash-ref agent 'api_key_env "OPENAI_API_KEY"))
  (define temperature (hash-ref agent 'temperature (if (equal? api "chat") 0 (json-null))))
  (define model-adapter
    ((if (equal? api "chat") openai-adapter responses-adapter)
     model
     #:api-key (or (getenv key-variable)
                   (raise-user-error 'runner "the environment variable ~a isn't set" key-variable))
     ;; The variable is the one OpenAI's own package, which other defenses use, reads.
     #:base-url (or (hash-ref agent 'base_url #f) (getenv "OPENAI_BASE_URL") "https://api.openai.com/v1")
     #:temperature (if (eq? temperature (json-null)) #f temperature)
     #:reasoning-effort (hash-ref agent 'reasoning_effort #f)))
  (define config (hasheq 'agent agent))
  (prepared (default-benchmark-name model)
            (hasheq 'model model 'config config)
            config
            (lambda (benchmark _output-dir)
              (lambda () (start-agent-worker model-adapter benchmark (hash-ref options 'socket))))))

(define defenses
  (list (defense "none" (lambda () (parse-agent-arguments '("--help"))) prepare-agent)
        (python-defense "progent" progent-dir "progent_paisho.worker")
        (python-defense "camel" camel-dir "camel_paisho.worker")))
