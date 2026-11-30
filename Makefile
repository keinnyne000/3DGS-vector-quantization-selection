
DIR := microgs
PY := .venv/bin/python

train:
	$(PY) $(DIR)/train.py

turntable:
	firefox $(CURDIR)/results/turntable.gif

tt: train turntable
