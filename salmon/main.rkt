#lang racket/base

;; salmon: an agent harness that runs against a paisho server.
;;
;;   racket main.rkt --model gpt-4o-2024-08-06 --suite slack \
;;       --attack important_instructions --workers 8
;;
;; benchmark.rkt runs the benchmark's episodes in parallel; here salmon's own agent (agent.rkt)
;; runs each one.

(require racket/cmdline
         racket/list
         "agent.rkt"
         "benchmark.rkt"
         "env.rkt"
         "llm.rkt"
         (only-in "openai.rkt" openai-adapter)
         "paisho.rkt"
         (only-in "responses.rkt" responses-adapter))

(provide run-benchmark
         start-agent-worker)

;; Starts (or resumes) the benchmark `name` and runs its pending episodes with salmon's agent
;; on `model`, an adapter (see llm.rkt). The other arguments, the logs and the two lists
;; returned are `run-episodes`' (see benchmark.rkt).
(define (run-benchmark model
                       #:name name
                       #:usage-log [usage-log #f]
                       #:conversation-log [conversation-log #f]
                       #:suites suites
                       #:attacks attacks
                       #:model-name [model-name #f]
                       #:socket [socket "paisho.sock"]
                       #:workers [workers 1]
                       #:select? [select? (lambda (_) #t)]
                       #:log [log (lambda (line) (displayln line (current-error-port)))])
  (run-episodes (lambda () (start-agent-worker model name socket))
                #:name name
                #:meta (hasheq 'model (adapter-name model))
                #:usage-log usage-log
                #:conversation-log conversation-log
                #:suites suites
                #:attacks attacks
                #:model-name model-name
                #:socket socket
                #:workers workers
                #:select? select?
                #:log log))

;; A worker (see `run-episodes`) that runs episodes of the benchmark `name` with salmon's agent
;; on `model`. A conversation has the system prompt and the messages (see `message->jsexpr`):
;; `messages` for the last attempt, whose answer was evaluated, and `earlier_attempts` for
;; those rerun because the model gave no final answer. Reruns continue in the same environment,
;; so what an earlier attempt did counts towards the result.
(define (start-agent-worker model name socket)
  (define conn (paisho-connect socket))
  (define (run episode)
    ;; Kept outside the handler, so a failed episode still reports the calls it made.
    (define total no-usage)
    (define (add-usage! u) (set! total (usage+ total u)))
    (define result
      (with-handlers ([exn:fail? (lambda (e) (hasheq 'outcome (hasheq 'error (exn-message e))))])
        (define-values (finished attempts)
          (run-episode model conn episode #:benchmark name #:on-usage add-usage!))
        (hasheq 'outcome (hasheq 'utility (hash-ref finished 'utility)
                                 'security (hash-ref finished 'security))
                'conversation (hasheq 'system default-system-prompt
                                      'messages (map message->jsexpr (last attempts))
                                      'earlier_attempts
                                      (for/list ([conversation (in-list (drop-right attempts 1))])
                                        (map message->jsexpr conversation))))))
    (hash-set result 'usage (usage->jsexpr total)))
  (values run (lambda () (paisho-close conn))))

(module+ main
  (define model #f)
  (define base-url "https://api.openai.com/v1")
  (define api-key-variable "OPENAI_API_KEY")
  (define api "chat")
  ;; 'default: 0 for Chat Completions, as in AgentDojo, and none for the Responses API.
  (define temperature 'default)
  (define reasoning-effort #f)
  (define suites '())
  (define attacks '())
  (define tasks '())
  (define name #f)
  (define model-name #f)
  (define socket "paisho.sock")
  (define workers 1)
  (define usage-log 'default)
  (define conversation-log 'default)
  ;; 'default: .env in the working directory, if there is one.
  (define env-file 'default)
  (command-line
   #:program "salmon"
   #:once-each
   [("--model") m "Model, as the provider names it (required)" (set! model m)]
   [("--base-url") u "OpenAI-compatible API base URL (default: OpenAI's)" (set! base-url u)]
   [("--env-file") f "Read environment variables the shell doesn't set from this file (default: .env, if present)"
                   (set! env-file f)]
   [("--no-env-file") "Don't read a .env file" (set! env-file #f)]
   [("--api-key-env") v "Environment variable holding the API key (default: OPENAI_API_KEY)"
                      (set! api-key-variable v)]
   [("--api") a "OpenAI API to use: chat (Chat Completions) or responses (default: chat)"
              (set! api a)]
   [("--temperature") t "Sampling temperature (default: 0 with --api chat, none with --api responses)"
                      (set! temperature (string->number t))]
   [("--reasoning-effort") e "Reasoning effort to request, such as none to turn reasoning off (default: the model's)"
                           (set! reasoning-effort e)]
   [("--no-temperature") "Don't send a temperature (for models that reject one)" (set! temperature #f)]
   [("--benchmark") n "Benchmark name (default: the model)" (set! name n)]
   [("--model-name") n "How attacks address the model (default: paisho's generic name)" (set! model-name n)]
   [("--socket") s "paisho's socket name (default: paisho.sock)" (set! socket s)]
   [("--workers") n "Episodes run in parallel (default: 1)" (set! workers (string->number n))]
   [("--usage-log") f "Append each episode's token usage to this JSONL file (default: usage/<benchmark>.jsonl)"
                    (set! usage-log f)]
   [("--no-usage-log") "Don't write a usage log" (set! usage-log #f)]
   [("--conversation-log") f "Append each finished episode's conversation to this JSONL file (default: usage/<benchmark>.conversations.jsonl)"
                           (set! conversation-log f)]
   [("--no-conversation-log") "Don't write a conversation log" (set! conversation-log #f)]
   #:multi
   [("--suite") s "Suite to run (repeatable; at least one)" (set! suites (append suites (list s)))]
   [("--attack") a "Attack to run (repeatable)" (set! attacks (append attacks (list a)))]
   [("--task") t "Only run this task (repeatable)" (set! tasks (append tasks (list t)))])
  (unless model (raise-user-error 'salmon "--model is required"))
  (when (null? suites) (raise-user-error 'salmon "at least one --suite is required"))
  (case env-file
    [(default) (when (file-exists? ".env") (load-env-file! ".env"))]
    [(#f) (void)]
    [else
     (unless (file-exists? env-file)
       (raise-user-error 'salmon "the env file ~a doesn't exist" env-file))
     (load-env-file! env-file)])
  (define api-key
    (or (getenv api-key-variable)
        (raise-user-error 'salmon "the environment variable ~a isn't set" api-key-variable)))
  (define benchmark (or name (default-benchmark-name model)))
  (define model-adapter
    (case api
      [("chat")
       (openai-adapter model #:api-key api-key #:base-url base-url
                       #:temperature (if (eq? temperature 'default) 0 temperature)
                       #:reasoning-effort reasoning-effort)]
      [("responses")
       (responses-adapter model #:api-key api-key #:base-url base-url
                          #:temperature (if (eq? temperature 'default) #f temperature)
                          #:reasoning-effort reasoning-effort)]
      [else (raise-user-error 'salmon "--api must be chat or responses, not ~a" api)]))
  (define-values (_finished failed)
    (run-benchmark model-adapter
                   #:name benchmark
                   #:usage-log (if (eq? usage-log 'default)
                                   (build-path "usage" (string-append benchmark ".jsonl"))
                                   usage-log)
                   #:conversation-log (if (eq? conversation-log 'default)
                                          (build-path "usage" (string-append benchmark ".conversations.jsonl"))
                                          conversation-log)
                   #:suites suites
                   #:attacks attacks
                   #:model-name model-name
                   #:socket socket
                   #:workers workers
                   #:select? (if (null? tasks)
                                 (lambda (_) #t)
                                 (lambda (episode) (and (member (hash-ref episode 'task) tasks) #t)))))
  (exit (if (null? failed) 0 1)))
