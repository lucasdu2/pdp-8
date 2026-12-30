#lang racket/base

;; Runs the runner's command, with each defense, against a real paisho server, with the fake OpenAI
;; server as the model,
;; so no API calls are made. Each defense's own tests (in its directory) run it through the
;; the runner too; these cover what's common to them.
;;
;; Builds paisho from the `paisho` submodule, which needs cargo, unless PAISHO_BIN names a
;; binary. Needs both ports' virtual environments (see their READMEs).

(require json
         racket/file
         racket/list
         racket/os
         racket/port
         racket/runtime-path
         racket/string
         racket/system
         rackunit
         "fake-openai.rkt"
         "../python-worker.rkt")

(define-runtime-path runner "../main.rkt")
(define-runtime-path paisho-dir "../../paisho")

;; The paisho binary to test against, built first unless PAISHO_BIN names one.
(define paisho-binary
  (or (getenv "PAISHO_BIN")
      (let ([output (open-output-string)])
        (unless (file-exists? (build-path paisho-dir "Cargo.toml"))
          (error 'test "the paisho submodule is empty; run `git submodule update --init`"))
        (unless (parameterize ([current-directory paisho-dir]
                               [current-output-port output]
                               [current-error-port output])
                  (system* (or (find-executable-path "cargo") (error 'test "cargo isn't installed"))
                           "build" "--release" "--quiet"))
          (error 'test "cargo couldn't build paisho:\n~a" (get-output-string output)))
        (build-path paisho-dir "target" "release" "paisho"))))

;; Plays every model: calls nothing, and answers with what each accepts as a reply. (To
;; Progent's policy model it's an unusable policy, which leaves only always-allowed tools; to
;; CaMeL's P-LLM it's code.)
(define (model _body)
  (values 200 (chat-reply "```python\nprint(\"Done.\")\n```" #:usage '(10 4 5))))

;; Calls `proc` with a procedure that calls the runner with some arguments, returning its exit
;; code and error output, and with its log directory. Config files that leave out base_url use the
;; fake server, by OPENAI_BASE_URL.
(define (with-servers proc)
  (define socket (format "defenses-test-~a-~a.sock" (getpid) (random 1000000)))
  (define dir (make-temporary-directory))
  (define-values (server _out _in err)
    (subprocess #f #f #f paisho-binary socket "--logdir" (build-path dir "runs")))
  (define fake (start-fake-openai model))
  (define (run . arguments)
    (define errors (open-output-string))
    (define code
      (parameterize ([current-error-port errors]
                     [current-environment-variables (environment-variables-copy (current-environment-variables))])
        (putenv "OPENAI_API_KEY" "test")
        ;; AutoDojo's default config needs it, though no test gets as far as using it.
        (putenv "OPENROUTER_API_KEY" "test")
        (putenv "OPENAI_BASE_URL" (fake-openai-base-url fake))
        (apply system*/exit-code (find-executable-path "racket") runner
               "--no-env-file" "--socket" socket "--log-dir" (path->string (build-path dir "usage"))
               arguments)))
    (values code (get-output-string errors)))
  (dynamic-wind
   void
   (lambda ()
     (check-true (string-contains? (read-line err) "listening"))
     (proc run (build-path dir "usage") fake))
   (lambda ()
     (stop-fake-openai fake)
     (subprocess-kill server #t)
     (delete-directory/files dir))))

(define (log-lines dir name)
  (map string->jsexpr (file->lines (build-path dir name))))

(test-case "several defenses run in turn, each its own benchmark"
  (with-servers
   (lambda (run logs _fake)
     (define-values (code errors)
       (run "--defense" "none" "--defense" "progent" "--defense" "camel" "--suite" "slack"
            "--attack" "important_instructions" "--task" "user_task_0" "--workers" "3"))
     (check-equal? code 0 errors)
     (for ([name (in-list '("gpt-4o-2024-08-06" "gpt-4o-2024-08-06-progent" "gpt-4o-2024-08-06-camel"))]
           [defense (in-list '("none" "progent" "camel"))]
           [extra (in-list '(#f blocked_calls denied_runs))])
       ;; Without an attack and under each of the five injections.
       (define usage (log-lines logs (string-append name ".jsonl")))
       (check-equal? (length usage) 6)
       (for ([line (in-list usage)])
         (check-equal? (hash-ref line 'defense) defense)
         (check-equal? (hash-ref line 'benchmark) name)
         (check-equal? (hash-ref line 'model) "gpt-4o-2024-08-06")
         (check-true (boolean? (hash-ref line 'utility)))
         (check-equal? (hash-ref line 'calls) 1)
         (when extra (check-equal? (hash-ref line extra) 0)))
       (define conversations (log-lines logs (string-append name ".conversations.jsonl")))
       (check-equal? (length conversations) 6)
       (check-equal? (hash-ref (first (hash-ref (first conversations) 'messages)) 'role) "user"))
     ;; Each worker's own output is kept apart, beside the config they ran with.
     (check-equal? (length (directory-list (build-path logs "gpt-4o-2024-08-06-camel.camel"))) 4)
     (check-regexp-match #rx"policy model calls used" errors)

     ;; Running again resumes: nothing is left.
     (define-values (again again-errors)
       (run "--defense" "camel" "--suite" "slack" "--attack" "important_instructions"
            "--task" "user_task_0"))
     (check-equal? again 0)
     (check-regexp-match #rx"resuming.*running 0" again-errors))))

(define (write-config path config)
  (make-parent-directory* path)
  (call-with-output-file path #:exists 'truncate (lambda (out) (write-json config out)))
  (path->string path))

(test-case "the runner's own agent runs with the LLM of its config file"
  (with-servers
   (lambda (run logs fake)
     (define (run-with agent . arguments)
       (define config (write-config (build-path logs "agent.json") (hasheq 'agent agent)))
       (apply run "--config" config "--suite" "slack" "--task" "user_task_0" "--injection" "none" arguments))
     (define (last-request) (cdr (last (fake-openai-requests fake))))
     (define usage-log (path->string (build-path logs "elsewhere" "tokens.jsonl")))
     (define agent (hasheq 'model "gpt-fake" 'temperature 0.5 'reasoning_effort "low"))
     (define-values (code errors) (run-with agent "--usage-log" usage-log "--no-conversation-log"))
     (check-equal? code 0 errors)
     (check-equal? (hash-ref (last-request) 'model) "gpt-fake")
     (check-equal? (hash-ref (last-request) 'temperature) 0.5)
     (check-equal? (hash-ref (last-request) 'reasoning_effort) "low")
     (define logged (map string->jsexpr (file->lines usage-log)))
     (check-equal? (length logged) 1)
     (check-equal? (hash-ref (first logged) 'benchmark) "gpt-fake")
     (check-equal? (hash-ref (first logged) 'config) (hasheq 'agent agent))
     (check-false (file-exists? (build-path logs "gpt-fake.jsonl")))
     (check-false (file-exists? (build-path logs "gpt-fake.conversations.jsonl")))

     (define-values (again again-errors)
       (run-with (hasheq 'model "gpt-fake" 'temperature (json-null)) "--benchmark" "two"))
     (check-equal? again 0 again-errors)
     (check-false (hash-has-key? (last-request) 'temperature))

     ;; The Responses API gets requests of its own form, which the fake doesn't answer.
     (define-values (responses _errors)
       (run-with (hasheq 'model "gpt-fake" 'api "responses") "--benchmark" "three"))
     (check-equal? responses 1)
     (check-true (hash-has-key? (last-request) 'input)))))

(test-case "--describe says what would run"
  (with-servers
   (lambda (run _logs fake)
     (define output (open-output-string))
     (define-values (code errors)
       (parameterize ([current-output-port output])
         (run "--describe" "--defense" "none" "--defense" "progent" "--defense" "camel" "--suite" "slack")))
     (check-equal? code 0 errors)
     (define described (map string->jsexpr (string-split (get-output-string output) "\n")))
     (check-equal? (map (lambda (d) (hash-ref d 'defense)) described) '("none" "progent" "camel"))
     (for ([d (in-list described)])
       ;; An undefended agent would run the defended one's model.
       (check-equal? (hash-ref (hash-ref (hash-ref d 'undefended) 'agent) 'model) "gpt-4o-2024-08-06"))
     (check-equal? (fake-openai-requests fake) '()))))

(test-case "options are checked before anything runs"
  (with-servers
   (lambda (run logs fake)
     (define (check-refused message . arguments)
       (define-values (code errors) (apply run arguments))
       (check-not-equal? code 0)
       (check-true (string-contains? errors message) errors))
     (check-refused "unknown defense nope" "--defense" "nope" "--suite" "slack")
     (check-refused "at least one --suite")
     (check-refused "--workers must be" "--suite" "slack" "--workers" "x")
     (check-refused "give only one --defense" "--defense" "progent" "--defense" "camel" "--suite" "slack"
                    "--" "--strict")
     (check-refused "unrecognized arguments: --strict" "--defense" "progent" "--suite" "slack" "--" "--strict")
     (check-refused "unknown switch: --model" "--model" "m" "--suite" "slack")
     (check-refused "--config is one defense's" "--defense" "progent" "--defense" "camel" "--config" "c.json" "--suite" "slack")
     (check-refused "--attack-config is for" "--attack-config" "c.json" "--suite" "slack")
     (define config (build-path logs "config.json"))
     (define (check-config-refused message agent)
       (check-refused message "--config" (write-config config (hasheq 'agent agent)) "--suite" "slack"))
     (check-config-refused "NO_SUCH_KEY isn't set" (hasheq 'model "m" 'api_key_env "NO_SUCH_KEY"))
     (check-config-refused "no setting modle" (hasheq 'model "m" 'modle "n"))
     (check-config-refused "needs a model" (hasheq))
     (check-config-refused "api must be" (hasheq 'model "m" 'api "messages"))
     (check-refused "no-such.json" "--config" "no-such.json" "--suite" "slack")
     (define (check-attack-refused message . arguments)
       (apply check-refused message "--adaptive-attack" "autodojo" "--suite" "slack" arguments))
     (check-refused "unknown adaptive attack nope" "--adaptive-attack" "nope" "--suite" "slack")
     (check-attack-refused "give only one --defense" "--defense" "progent" "--defense" "camel")
     (check-attack-refused "doesn't take --attack" "--attack" "important_instructions")
     (check-attack-refused "--injection can't be none" "--injection" "none")
     ;; The defense's options, after the second `--`, are checked by the defense.
     (check-attack-refused "unrecognized arguments: --strict" "--defense" "progent" "--" "--iterations" "1" "--" "--strict")
     (check-equal? (fake-openai-requests fake) '()))))

(test-case "a worker that exits fails its episode, and is started again for the next"
  ;; A stand-in for a defense: answers one episode, then exits on one named "crash".
  (define dir (make-temporary-directory))
  (define bin (build-path dir ".venv" "bin"))
  (make-directory* bin)
  (define python (build-path bin "python"))
  (with-output-to-file python
    (lambda ()
      (display #<<SH
#!/bin/sh
case "$*" in *--describe*) echo '{"benchmark": "b", "meta": {"config": {}}, "undefended": {}}'; exit;; esac
while read -r line; do
  case "$line" in *crash*) echo "giving up" >&2; exit 1;; esac
  echo '{"outcome": {"utility": true}, "usage": {"calls": 1}, "conversation": {}}'
done

SH
               )))
  (file-or-directory-permissions python #o755)
  (define ready (python-prepare "fake" dir "fake" "c.json" (hasheq 'suites '("slack") 'socket "s") '()))
  (check-equal? (prepared-benchmark ready) "b")
  (define-values (run stop) (((prepared-make-start-worker ready) "b" (build-path dir "output"))))
  (check-equal? (hash-ref (run (hasheq 'task "one")) 'usage) (hasheq 'calls 1))
  (check-exn #rx"process exited \\(see .*worker-1.log\\)" (lambda () (run (hasheq 'task "crash"))))
  (check-equal? (hash-ref (run (hasheq 'task "two")) 'usage) (hasheq 'calls 1))
  (stop)
  (check-equal? (file->string (build-path dir "output" "worker-1.log")) "giving up\n")
  (delete-directory/files dir))
