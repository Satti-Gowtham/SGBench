.PHONY: test demo aggregate clean

test:
	python3 -m unittest discover -s tests

demo:
	python3 scripts/run.py --model scripted --repeats 2 --out results/demo

aggregate:
	python3 scripts/aggregate.py results/

clean:
	rm -rf results
