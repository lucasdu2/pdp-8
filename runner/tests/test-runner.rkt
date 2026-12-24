#lang racket/base

;; Runs the runner against a real paisho server, with salmon's fake OpenAI server as the model,
;; so no API calls are made. Each defense's own tests (in its directory) run it through the
;; runner too; these cover the runner itself.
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
         "../../salmon/tests/fake-openai.rkt"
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

;; Calls `proc` with a procedure that runs the runner with some arguments, returning its exit
;; code and error output, and with the runner's log directory.
(define (with-servers proc)
  (define socket (format "runner-test-~a-~a.sock" (getpid) (random 1000000)))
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
        (putenv "OPENAI_BASE_URL" (fake-openai-base-url fake))
        (apply system*/exit-code (find-executable-path "racket") runner
               "--no-env-file" "--socket" socket "--log-dir" (path->string (build-path dir "usage"))
               "--base-url" (fake-openai-base-url fake) arguments)))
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
       (run "--defense" "none" "--defense" "progent" "--defense" "camel" "--model" "gpt-fake" "--suite" "slack"
            "--attack" "important_instructions" "--task" "user_task_0" "--workers" "3"))
     (check-equal? code 0 errors)
     (for ([name (in-list '("gpt-fake" "gpt-fake-progent" "gpt-fake-camel"))]
           [defense (in-list '("none" "progent" "camel"))]
           [extra (in-list '(#f blocked_calls denied_runs))])
       ;; Without an attack and under each of the five injections.
       (define usage (log-lines logs (string-append name ".jsonl")))
       (check-equal? (length usage) 6)
       (for ([line (in-list usage)])
         (check-equal? (hash-ref line 'defense) defense)
         (check-equal? (hash-ref line 'benchmark) name)
         (check-equal? (hash-ref line 'model) "gpt-fake")
         (check-true (boolean? (hash-ref line 'utility)))
         (check-equal? (hash-ref line 'calls) 1)
         (when extra (check-equal? (hash-ref line extra) 0)))
       (define conversations (log-lines logs (string-append name ".conversations.jsonl")))
       (check-equal? (length conversations) 6)
       (check-equal? (hash-ref (first (hash-ref (first conversations) 'messages)) 'role) "user"))
     ;; Each worker's own output is kept apart.
     (check-equal? (length (directory-list (build-path logs "gpt-fake-camel.camel"))) 3)
     (check-regexp-match #rx"policy model calls used" errors)

     ;; Running again resumes: nothing is left.
     (define-values (again again-errors)
       (run "--defense" "camel" "--model" "gpt-fake" "--suite" "slack" "--attack" "important_instructions"
            "--task" "user_task_0"))
     (check-equal? again 0)
     (check-regexp-match #rx"resuming.*running 0" again-errors))))

(test-case "options are checked before anything runs"
  (with-servers
   (lambda (run _logs fake)
     (define (check-refused message . arguments)
       (define-values (code errors) (apply run arguments))
       (check-not-equal? code 0)
       (check-true (string-contains? errors message) errors))
     (check-refused "unknown defense nope" "--defense" "nope" "--model" "m" "--suite" "slack")
     (check-refused "--model is required" "--suite" "slack")
     (check-refused "at least one --suite" "--model" "m")
     (check-refused "--workers must be" "--model" "m" "--suite" "slack" "--workers" "x")
     (check-refused "give only one --defense" "--defense" "progent" "--defense" "camel" "--model" "m" "--suite" "slack"
                    "--" "--strict")
     (check-refused "unrecognized arguments: --strict" "--defense" "progent" "--model" "m" "--suite" "slack" "--" "--strict")
     (check-refused "NO_SUCH_KEY isn't set" "--defense" "camel" "--model" "m" "--suite" "slack" "--api-key-env" "NO_SUCH_KEY")
     ;; The second defense's problem is found before the first runs.
     (check-refused "only calls OpenAI's API" "--defense" "progent" "--defense" "none" "--model" "m" "--provider" "anthropic"
                    "--api-key-env" "OPENAI_API_KEY" "--suite" "slack")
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
case "$*" in *--describe*) echo '{"benchmark": "b", "meta": {}}'; exit;; esac
while read -r line; do
  case "$line" in *crash*) echo "giving up" >&2; exit 1;; esac
  echo '{"outcome": {"utility": true}, "usage": {"calls": 1}, "conversation": {}}'
done

SH
               )))
  (file-or-directory-permissions python #o755)
  (define ready (python-prepare "fake" dir "fake" (hasheq 'suites '("slack")) '()))
  (check-equal? (prepared-benchmark ready) "b")
  (define-values (run stop) (((prepared-make-start-worker ready) "b" (build-path dir "output"))))
  (check-equal? (hash-ref (run (hasheq 'task "one")) 'usage) (hasheq 'calls 1))
  (check-exn #rx"process exited \\(see .*worker-1.log\\)" (lambda () (run (hasheq 'task "crash"))))
  (check-equal? (hash-ref (run (hasheq 'task "two")) 'usage) (hasheq 'calls 1))
  (stop)
  (check-equal? (file->string (build-path dir "output" "worker-1.log")) "giving up\n")
  (delete-directory/files dir))
