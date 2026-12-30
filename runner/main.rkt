#lang racket/base

;; The runner: runs paisho benchmarks with one of the defenses in this repository or, by default,
;; with a bare agent of its own that has none.
;;
;;   racket runner/main.rkt --suite slack \
;;       --attack important_instructions --workers 8
;;   racket runner/main.rkt --defense progent --suite slack \
;;       --attack important_instructions --workers 8 -- --only-allow-narrow
;;   racket runner/main.rkt --adaptive-attack autodojo --defense progent \
;;       --suite slack --workers 8 -- --iterations 4 -- --only-allow-narrow
;;
;; Options after `--` are the defense's own or, with --adaptive-attack, the attack's, with the
;; defense's after a second `--`. benchmark.rkt runs the episodes in parallel and logs them;
;; defenses.rkt has what runs each one, and adaptive-attacks.rkt the adaptive attacks. Which LLMs a
;; defense or attack needs is its own business: they're set in its config file.

(module+ main
  (require json
           racket/cmdline
           racket/list
           racket/string
           "adaptive-attacks.rkt"
           "benchmark.rkt"
           "defenses.rkt"
           "env.rkt")

  (define options (make-hasheq))
  (define ((set-option! key) value) (hash-set! options key value))
  (define ((add-option! key) value) (hash-update! options key (lambda (vs) (append vs (list value))) '()))
  (define (option key [default #f]) (hash-ref options key default))

  (define (user-error format . arguments)
    (apply raise-user-error 'runner format arguments))

  (define names (string-join (map defense-name defenses) ", "))

  (define own-arguments
    (command-line
     #:program "runner"
     #:usage-help
     "Options after -- are the defense's own; --defense <defense> -- --help lists them."
     "With --adaptive-attack they are the attack's, and the defense's go after a second --."
     #:once-each
     [("--adaptive-attack") a "Search for injections that work against the model and defense, rather than run a benchmark: autodojo"
                            ((set-option! 'adaptive-attack) a)]
     [("--config") f "The defense's config file, which sets its LLMs (default: config.json in the defense's directory)"
                   ((set-option! 'config) f)]
     [("--attack-config") f "The adaptive attack's config file, which sets its LLMs (default: config.json in its directory)"
                          ((set-option! 'attack-config) f)]
     [("--describe") "Check the options, print a JSON line on what each defense would run, and exit"
                     (hash-set! options 'describe #t)]
     [("--benchmark") n "Benchmark name (default: from the defense, its models and its options)"
                      ((set-option! 'benchmark) n)]
     [("--model-name") n "How attacks address the model (default: paisho's generic name)" ((set-option! 'model-name) n)]
     [("--socket") s "paisho's socket name (default: paisho.sock)" ((set-option! 'socket) s)]
     [("--workers") n "Episodes run in parallel (default: 1)" ((set-option! 'workers) n)]
     [("--log-dir") d "Directory for the usage and conversation logs and the defense's own output (default: usage)"
                    ((set-option! 'log-dir) d)]
     [("--usage-log") f "Append each episode's token usage to this JSONL file (default: <benchmark>.jsonl in --log-dir)"
                      ((set-option! 'usage-log) f)]
     [("--no-usage-log") "Don't write a usage log" (hash-set! options 'usage-log 'none)]
     [("--conversation-log") f "Append each finished episode's conversation to this JSONL file (default: <benchmark>.conversations.jsonl in --log-dir)"
                             ((set-option! 'conversation-log) f)]
     [("--no-conversation-log") "Don't write a conversation log" (hash-set! options 'conversation-log 'none)]
     [("--env-file") f "Read environment variables the shell doesn't set from this file (default: .env, if present)"
                     ((set-option! 'env-file) f)]
     [("--no-env-file") "Don't read a .env file" (hash-set! options 'no-env-file #t)]
     #:multi
     [("--defense") d "Defense to run: none (the runner's own agent, undefended), progent or camel (repeatable: each runs in turn; default: none)"
                    ((add-option! 'defenses) d)]
     [("--suite") s "Suite to run (repeatable; at least one)" ((add-option! 'suites) s)]
     [("--attack") a "Attack to run (repeatable)" ((add-option! 'attacks) a)]
     [("--task") t "Only run this task (repeatable)" ((add-option! 'tasks) t)]
     [("--injection") i "Only run episodes with this injection task, or none for those without one (repeatable)"
                      ((add-option! 'injections) i)]
     #:args own-arguments
     own-arguments))

  (define adaptive
    (let ([name (option 'adaptive-attack)])
      (and name
           (or (findf (lambda (a) (equal? (adaptive-attack-name a) name)) adaptive-attacks)
               (user-error "unknown adaptive attack ~a (choose from ~a)" name
                           (string-join (map adaptive-attack-name adaptive-attacks) ", "))))))
  (define-values (attack-arguments defense-arguments)
    (if adaptive
        (let-values ([(attack rest) (splitf-at own-arguments (lambda (a) (not (equal? a "--"))))])
          (values attack (if (null? rest) '() (cdr rest))))
        (values '() own-arguments)))

  (define chosen
    (for/list ([name (in-list (remove-duplicates (option 'defenses '("none"))))])
      (or (findf (lambda (d) (equal? (defense-name d) name)) defenses)
          (user-error "unknown defense ~a (choose from ~a)" name names))))

  (when (and (pair? (cdr chosen)) (pair? defense-arguments))
    (user-error "options after -- are one defense's own, so give only one --defense with them"))
  (when (and (pair? (cdr chosen)) (option 'benchmark))
    (user-error "--benchmark names one defense's benchmark, so give only one --defense with it"))
  (when (and (pair? (cdr chosen)) (option 'config))
    (user-error "--config is one defense's, so give only one --defense with it"))
  (when (and (option 'attack-config) (not adaptive))
    (user-error "--attack-config is for --adaptive-attack; a defense's config file is --config"))
  (when (and (option 'describe) adaptive)
    (user-error "--describe is for defenses, not --adaptive-attack"))

  (when (and adaptive (pair? (cdr chosen)))
    (user-error "--adaptive-attack attacks one defense, so give only one --defense with it"))

  ;; An adaptive attack or defense prints its own options, whatever else is missing.
  (when (member "--help" attack-arguments)
    (exit ((adaptive-attack-help adaptive))))
  (when (member "--help" defense-arguments)
    ((defense-help (car chosen)))
    (exit 0))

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

  (when (option 'describe)
    (for ([d (in-list chosen)] [p (in-list ready)])
      (write-json (hasheq 'defense (defense-name d) 'benchmark (prepared-benchmark p) 'meta (prepared-meta p)
                          'undefended (prepared-undefended p)))
      (newline))
    (exit 0))

  (when adaptive
    (exit ((adaptive-attack-run adaptive) options (defense-name (car chosen)) (car ready)
                                          attack-arguments defense-arguments)))

  (define failures
    (for/sum ([d (in-list chosen)] [p (in-list ready)])
      (define benchmark (or (option 'benchmark) (prepared-benchmark p)))
      (define (log-path suffix) (build-path log-dir (string-append benchmark suffix)))
      (define (log-file key suffix)
        (case (option key)
          [(none) #f]
          [(#f) (log-path suffix)]
          [else (option key)]))
      (define pool
        (make-worker-pool
         ((prepared-make-start-worker p) benchmark (log-path (string-append "." (defense-name d))))))
      (define-values (_finished failed)
        (run-episodes pool
                      #:name benchmark
                      #:meta (hash-set (prepared-meta p) 'defense (defense-name d))
                      #:usage-log (log-file 'usage-log ".jsonl")
                      #:conversation-log (log-file 'conversation-log ".conversations.jsonl")
                      #:suites (option 'suites)
                      #:attacks (option 'attacks '())
                      #:model-name (option 'model-name)
                      #:socket (option 'socket)
                      #:workers workers
                      #:select? select?))
      (stop-worker-pool! pool)
      (length failed)))
  (exit (if (zero? failures) 0 1)))
