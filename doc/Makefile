# Build the documentation of tensap. Where to edit what: README.md.
#
#   make html    the whole site, examples executed (outputs cached)
#   make fast    the site without executing the examples, to read the text
#   make clean   remove everything the build made (_build/ and generated/)
#
# The pages are read from this folder, the configuration from tooling/.

SPHINXOPTS    ?= -W --keep-going -T
SPHINXBUILD   ?= sphinx-build
SOURCEDIR     = .
CONFDIR       = tooling
BUILDDIR      = _build

html:
	@$(SPHINXBUILD) -M html "$(SOURCEDIR)" "$(BUILDDIR)" -c "$(CONFDIR)" $(SPHINXOPTS) $(O)

fast:
	@$(SPHINXBUILD) -M html "$(SOURCEDIR)" "$(BUILDDIR)" -c "$(CONFDIR)" $(SPHINXOPTS) -D plot_gallery=0 $(O)

clean:
	rm -rf "$(BUILDDIR)"
	find generated -mindepth 1 -maxdepth 1 ! -name README.md -exec rm -rf {} +
	rm -f sg_execution_times.rst

# Any other target of sphinx-build (latexpdf, linkcheck...).
%: Makefile
	@$(SPHINXBUILD) -M $@ "$(SOURCEDIR)" "$(BUILDDIR)" -c "$(CONFDIR)" $(SPHINXOPTS) $(O)

.PHONY: html fast clean Makefile
