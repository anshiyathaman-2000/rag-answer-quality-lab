install:
	pip install -r requirements.txt
eval:
	python eval/run_eval.py
test:
	pytest -q
