.PHONY: test lint up whoami

test:
	pytest --cov=src --cov=tests --cov-fail-under=95

lint:
	flake8 --max-line-length 120
	pyright

up:
	docker compose up --build

whoami:
	gh api user --jq .login
	git config user.email
