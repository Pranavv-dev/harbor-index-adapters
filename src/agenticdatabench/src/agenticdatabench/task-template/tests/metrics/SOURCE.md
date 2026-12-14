# Source of these files

Upstream's grader, copied from AgenticDataBench
(https://github.com/AgenticDataBench/AgenticDataBench, Apache-2.0, see LICENSE).

- `__init__.py`, `ml.py`, `myjson.py`, `table.py`, `text.py`, `script/`: unchanged from
  `testbed/da_agent/evaluators/metrics/` at commit `078b4f4`.
- `image.py`: the file from `078b4f4` with one change (commit `5f8c229` on the
  adapter's fork branch `harbor-adapter-078b4f4`): the agent's result `.npy` is loaded
  with `load_untrusted_npy`, which unpickles only numpy arrays, dtypes and scalars.
  Upstream's `np.load(..., allow_pickle=True)` would run code from a crafted file in the
  grader. A file that doesn't load scores the numpy check 0, as a missing one does. The
  gold `.npy` files are still read with `np.load`, and every one of them also loads with
  `load_untrusted_npy`.

`../da_utils.py` is `testbed/da_agent/envs/utils.py` at `078b4f4`, unchanged (for
`timeout`). `../../environment/image.py` is `testbed/da_agent/configs/scripts/image.py`
at `078b4f4` without the docstring's reference link to its da-code origin (the agent
sees this file); the code is unchanged.
