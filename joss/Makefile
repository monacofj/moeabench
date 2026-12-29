.PHONY: all pdf check clean

all: pdf

check:
	@test -f paper.md || { echo "Missing paper.md"; exit 1; }
	@test -f paper.bib || { echo "Missing paper.bib"; exit 1; }
	@command -v docker >/dev/null 2>&1 || { echo "Docker is required to build the JOSS PDF (openjournals/inara)."; exit 1; }
	@echo "JOSS source files and Docker found."

pdf: check
	docker run --rm \
		--volume "$(CURDIR):/data" \
		--user "$$(id -u):$$(id -g)" \
		--env JOURNAL=joss \
		openjournals/inara

clean:
	rm -f paper.pdf
