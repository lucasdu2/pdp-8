#lang racket/base

;; Runs paisho benchmarks with the defenses in this repository, on salmon's harness.
;;
;;   racket runner/main.rkt --defense progent --model gpt-4o-2024-08-06 --suite banking \
;;       --attack important_instructions --workers 8 -- --only-allow-narrow
;;
;; Options after `--` are the defense's own. salmon's benchmark.rkt runs the episodes in
;; parallel and logs them; defenses.rkt has what each defense adds.

(require racket/cmdline
         racket/list
         racket/string
         "../salmon/benchmark.rkt"
         "../salmon/env.rkt"
         "defenses.rkt")

(define options (make-hasheq))
(define ((set-option! key) value) (hash-set! options key value))
(define ((add-option! key) value) (hash-update! options key (lambda (vs) (append vs (list value))) '()))
(define (option key [default #f]) (hash-ref options key default))

(define (user-error format . arguments)
  (apply raise-user-error 'runner format arguments))

(define names (string-join (map defense-name defenses) ", "))

(define defense-arguments
  (command-line
   #:program "runner"
   #:usage-help
   "Options after -- are the defense's own; --defense <defense> -- --help lists them."
   #:once-each
   [("--model") m "Model, as the provider names it (required)" ((set-option! 'model) m)]
   [("--provider") p "The model's API: openai (or a compatible service) or anthropic (default: anthropic for claude... models)"
                   ((set-option! 'provider) p)]
   [("--base-url") u "The model's API base URL (default: the provider's)" ((set-option! 'base-url) u)]
   [("--api-key-env") v "Environment variable holding the model's API key (default: OPENAI_API_KEY or ANTHROPIC_API_KEY, by provider)"
                      ((set-option! 'api-key-env) v)]
   [("--reasoning-effort") e "Reasoning effort to ask an OpenAI model for (default: the model's)"
                           ((set-option! 'reasoning-effort) e)]
   [("--no-temperature") "Don't send a temperature (for models that reject one)" (hash-set! options 'no-temperature #t)]
   [("--benchmark") n "Benchmark name (default: from the model, the defense and its options)"
                    ((set-option! 'benchmark) n)]
   [("--model-name") n "How attacks address the model (default: paisho's generic name)" ((set-option! 'model-name) n)]
   [("--socket") s "paisho's socket name (default: paisho.sock)" ((set-option! 'socket) s)]
   [("--workers") n "Episodes run in parallel (default: 1)" ((set-option! 'workers) n)]
   [("--log-dir") d "Directory for the usage and conversation logs and the defense's own output (default: usage)"
                  ((set-option! 'log-dir) d)]
   [("--env-file") f "Read environment variables the shell doesn't set from this file (default: .env, if present)"
                   ((set-option! 'env-file) f)]
   [("--no-env-file") "Don't read a .env file" (hash-set! options 'no-env-file #t)]
   #:multi
   [("--defense") d "Defense to run: none (salmon's undefended agent), progent or camel (repeatable: each runs in turn; default: none)"
                  ((add-option! 'defenses) d)]
   [("--suite") s "Suite to run (repeatable; at least one)" ((add-option! 'suites) s)]
   [("--attack") a "Attack to run (repeatable)" ((add-option! 'attacks) a)]
   [("--task") t "Only run this task (repeatable)" ((add-option! 'tasks) t)]
   [("--injection") i "Only run episodes with this injection task, or none for those without one (repeatable)"
                    ((add-option! 'injections) i)]
   #:args defense-arguments
   defense-arguments))

(define chosen
  (for/list ([name (in-list (remove-duplicates (option 'defenses '("none"))))])
    (or (findf (lambda (d) (equal? (defense-name d) name)) defenses)
        (user-error "unknown defense ~a (choose from ~a)" name names))))

(when (and (pair? (cdr chosen)) (pair? defense-arguments))
  (user-error "options after -- are one defense's own, so give only one --defense with them"))
(when (and (pair? (cdr chosen)) (option 'benchmark))
  (user-error "--benchmark names one defense's benchmark, so give only one --defense with it"))

;; A defense prints its own options, whatever else is missing.
(when (member "--help" defense-arguments)
  ((defense-help (car chosen)))
  (exit 0))

(unless (option 'model) (user-error "--model is required"))
(when (null? (option 'suites '())) (user-error "at least one --suite is required"))
(define workers
  (let ([n (string->number (option 'workers "1"))])
    (if (exact-positive-integer? n) n (user-error "--workers must be a positive integer, not ~a" (option 'workers)))))

(unless (option 'no-env-file)
  (define env-file (option 'env-file ".env"))
  (cond
    [(file-exists? env-file) (load-env-file! env-file)]
    [(option 'env-file) (user-error "the env file ~a doesn't exist" env-file)]))

(hash-set! options 'socket (option 'socket "paisho.sock"))
(define log-dir (option 'log-dir "usage"))

(define (matches? wanted value)
  (or (null? wanted) (and (member value wanted) #t)))
(define (select? episode)
  (define (field key) (let ([v (hash-ref episode key)]) (if (string? v) v "none")))
  (and (matches? (option 'tasks '()) (field 'task))
       (matches? (option 'injections '()) (field 'injection))))

;; Each defense's options are checked before any runs.
(define ready
  (for/list ([d (in-list chosen)])
    ((defense-prepare d) (make-immutable-hasheq (hash->list options)) defense-arguments)))

(define failures
  (for/sum ([d (in-list chosen)] [p (in-list ready)])
    (define benchmark (or (option 'benchmark) (prepared-benchmark p)))
    (define (log-path suffix) (build-path log-dir (string-append benchmark suffix)))
    (define-values (_finished failed)
      (run-episodes ((prepared-make-start-worker p) benchmark (log-path (string-append "." (defense-name d))))
                    #:name benchmark
                    #:meta (hash-set (prepared-meta p) 'defense (defense-name d))
                    #:usage-log (log-path ".jsonl")
                    #:conversation-log (log-path ".conversations.jsonl")
                    #:suites (option 'suites)
                    #:attacks (option 'attacks '())
                    #:model-name (option 'model-name)
                    #:socket (option 'socket)
                    #:workers workers
                    #:select? select?))
    (length failed)))
(exit (if (zero? failures) 0 1))
