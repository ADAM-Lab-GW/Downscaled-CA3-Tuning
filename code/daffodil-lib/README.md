# daffodil-lib

> **Snapshot for Kilgore et al. (arXiv:2609.16429).** This copy of the Daffodil library includes the CA3 small-scale network scripts used in the paper. See the top-level [README](../../README.md) for which scripts and mappings produced each result. The paper's final hardware mapping is in `data/complete_net_map/`, and the physical-board run command is in `full_run.sh`. Links below point to the lab's upstream repository.

Daffodil API library. See [documentation](https://literate-carnival-39mj544.pages.github.io/) for details.

## Quick Install

`pip install -r requirements.txt`

`pip install -e daffodillib`

## Development
Utilize the [discussions](https://github.com/ADAM-Lab-GW/daffodil-lib/discussions) for any general questions, or to talk about any interesting projects you are working on :sunglasses:

For bugs, features, or documentation requests use the [issues](https://github.com/ADAM-Lab-GW/daffodil-lib/issues) page so we can handle it accordingly.

All changes need to be submitted as [pull requests](https://github.com/ADAM-Lab-GW/daffodil-lib/pulls) where we can ensure everything is up to date and functioning.
Prior to submitting a pull request, ensure that your code will pass linting and formatting using the following command:
```
pre-commit run --all-files
```

Which should auto reformat files, and flag any other notes that can make your code cleaner.
