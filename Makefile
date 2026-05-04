.PHONY: install train monitor-clean monitor-drift monitor-partial test up down

install:
	pip install -r requirements.txt

train:
	python src/train.py

monitor-clean:
	python src/monitor.py --mode clean

monitor-drift:
	python src/monitor.py --mode drift

monitor-partial:
	python src/monitor.py --mode partial

monitor-serve:
	python src/monitor.py --mode drift --serve --port 8000

test:
	python -m pytest tests/ -v

up:
	docker-compose up -d

down:
	docker-compose down
