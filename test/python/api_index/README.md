# Python API index

`api_index.txt` lists the imperative op APIs: the public functions exported
from `cudnn.ops` and its families (see
[API conventions](../../../docs/operations/api_conventions.md)). Classes,
constants and modules are not indexed, and neither is any other package.

`api_index_modules.txt` lists the checked modules as sorted, unique dotted
names: `cudnn.ops` and each family. The scanner compares the public functions
in their `__all__` against `api_index.txt`. Import failures, invalid `__all__`
declarations, unresolved exports, an exported family missing from
`api_index_modules.txt`, and API additions or removals fail the check.

## Run

From the repository root, install a wheel built from the same source revision.
The environment needs the CUDA/cuDNN libraries and Python dependencies required
by the listed modules. No GPU is needed.

```bash
python3 -m pip install --no-deps --target api_index_wheel build/wheel/*.whl
CUDA_VISIBLE_DEVICES='' CUDNN_API_INDEX_PACKAGE_ROOT="$PWD/api_index_wheel/cudnn" \
  python3 -m unittest discover -s test/python/api_index -p test_api_index.py -v
```

`CUDNN_API_INDEX_PACKAGE_ROOT` selects the package to inspect. Without it, only
fixture tests run and the runtime baseline check is skipped.

## Update the baseline

For an intentional API change, regenerate the baseline and review the diff:

```bash
CUDA_VISIBLE_DEVICES='' python3 test/python/api_index/api_index.py \
  --package-root api_index_wheel/cudnn --write
git diff -- test/python/api_index/api_index.txt
```

Add a new family to `api_index_modules.txt`.
