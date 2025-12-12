# Extending AnalyzerHub with New Tools

AnalyzerHub (`emseek/agents/analyzerhub_agent.py`) is the LLM-routed controller that turns natural language analysis requests into concrete tool executions under `emseek.tools`. This document explains the contracts you must satisfy when introducing a new tool so that it can be dispatched, validated, and summarized by AnalyzerHub without manual intervention.

## 1. Understand the call flow

1. Maestro (or an API client) sends AnalyzerHub `{tool?, task?, params?, text?, images?, cifs?}`.
2. `controller_validate_and_fix` in `AnalyzerHubAgent` normalizes payloads, backfills `params.image_path` / `params.cif_path` from the unified inputs, and performs minimal validation.
3. `_prepare_tool_params` reshapes the params for the concrete tool (ensuring files exist, creating output paths under `history/<session>/analyzerhub/`).
4. `run_tool` from `emseek.tools` finds the callable in `TOOL_REGISTRY`, adapts its signature, and executes it.
5. AnalyzerHub inspects the returned dict for `status`, `message`, and any `output_*` paths, adds provenance, and optionally captions generated images.

To integrate seamlessly, every new tool must fit into this pipeline with predictable inputs, outputs, and metadata.

## 2. Implement the tool

Pick the location that best matches the dependencies:

- **Lightweight analysis routines** (NumPy, scikit-image, pymatgen, etc.) should live in `emseek/tools/analysis_tools.py` as plain functions.
- **Stateful or parameter-heavy utilities** should subclass `BaseTool` (see `emseek/tools/base.py`) and expose an `execute(self, input_json: dict, **kwargs) -> dict`. Existing examples reside in `emseek/tools/image.py`, `mask.py`, and `particle.py`.

Implementation guidelines:

- Accept a _single_ `dict` of parameters so AnalyzerHub can forward its normalized inputs directly.
- Read-only operations should not mutate global state; write artefacts only under paths provided in the params (AnalyzerHub passes `out_dir` by default).
- Return a JSON-serializable dictionary. Success responses should contain `{"status": "success", ...}` plus any rich metadata. Failures must emit `{"status": "error", "message": "human readable issue"}`; AnalyzerHub surfaces this verbatim.
- When emitting files (images, CSVs, charts), place the absolute path in a field named `output_image_path`, `output_histogram_path`, `output_chart_path`, or `output_*` so AnalyzerHub can discover and stream it.

### Custom tool example

If you are integrating a lab-specific model or post-processing routine, add a dedicated module (e.g., `emseek/tools/custom_mygroup.py`) and implement either a function or a `BaseTool` subclass. Minimal template:

```python
# emseek/tools/custom_mygroup.py
from emseek.tools.base import BaseTool
from emseek.tools.utils import ensure_array  # example helper

class MyGroupSuperResTool(BaseTool):
    def __init__(self):
        super().__init__("MyGroupSuperResTool", "Upscales HAADF crops with our diffusion checkpoint.")

    def execute(self, input_json: dict, **kwargs) -> dict:
        image_path = input_json["image_path"]
        output_path = input_json.get("output_image_path")
        scale = float(input_json.get("scale", 2.0))
        # ... run inference, write output_path ...
        return {
            "status": "success",
            "message": f"Upscaled by {scale}×",
            "output_image_path": output_path,
            "scale": scale,
        }
```

Place any heavy dependencies inside the module’s scope (lazy import) so AnalyzerHub can still import the registry even if your runtime requirements are absent.

## 3. Register the tool with AnalyzerHub

All routing happens through `emseek/tools/__init__.py`:

1. **Add the callable to `TOOL_REGISTRY`.** The value must be the function itself or `MyTool().execute`. AnalyzerHub never instantiates classes for you.
2. **(Optional) Define aliases** in `TOOL_ALIASES` if you want Maestro prompts or users to refer to the tool with alternative names. `resolve_tool` maps aliases before `run_tool` executes.
3. **Describe the tool** inside `AnalyzerHubAgent._tool_descriptions` so the LLM-based selector can present meaningful options.
4. **Update `_prepare_tool_params`.** Add a branch that maps unified payloads onto the tool’s inputs, fills defaults (e.g., generate `output_*` paths with `_default_outfile`), and verifies required files by calling `ensure_file`. If no branch is provided, AnalyzerHub passes the params verbatim—only do this if the tool already conforms to the unified schema.

When the tool should be auto-picked for natural-language tasks, extend `_decide_tool_heuristic` with a keyword heuristic and ensure `_closest_tool` can describe it accurately via `_tool_descriptions`.

### Calling the custom tool

Once registered, AnalyzerHub can run the tool with a payload such as:

```json
{
  "tool": "mygroup_super_res",
  "params": {
    "image_path": "samples/haadf.png",
    "output_image_path": "history/user/session/analyzerhub/my_super_res.png",
    "scale": 3.0
  }
}
```

If you prefer natural-language routing, omit `tool` and provide a descriptive `task` (e.g., `"task": "apply MyGroup super-resolution to the latest HAADF image"`). Ensure `_decide_tool_heuristic` or `_closest_tool` can map the task text onto your canonical key; otherwise the Maestro planner cannot auto-discover the capability.

## 4. Keep prompts and docs in sync

AnalyzerHub instructions shown to the routing LLM live in `docs/prompts.md` under “AnalyzerHubAgent”. After adding a substantial capability, update that section (or the public README) so users understand the new verbs the agent recognizes. If the tool requires non-obvious parameters, document them in-line near the implementation and, if needed, add guardrails inside `controller_validate_and_fix`.

## 5. Test the full stack

1. Drop sample data under `samples/` or refer to files saved in `history/<user>/<session>/artifacts/`.
2. Use the Python API to call the platform:

   ```python
   from emseek.core.platform import Platform
   import cfg

   platform = Platform(cfg)
   platform.init_agent()

   payload = {
       "tool": "your_tool_key",
       "params": {"image_path": "samples/example.png"}
   }
   for frame in platform.query_unified(payload):
       print(frame)
   ```

3. Inspect the streamed NDJSON and the resulting artefacts under `history/.../analyzerhub/` to ensure the tool’s metadata and output paths are captured.

4. Exercise the natural-language path by omitting `tool` and providing `task` text; confirm `_decide_tool_llm` or heuristic routing selects your tool and that the validation errors are actionable when required inputs are missing.

## 6. Submission checklist

- [ ] Tool implementation builds and unit runs locally (if applicable).
- [ ] `TOOL_REGISTRY`, optional aliases, and `_tool_descriptions` include the new entry.
- [ ] `_prepare_tool_params` and `_decide_tool_heuristic` (if needed) understand the tool’s inputs.
- [ ] Returned metadata follows the `{status, message, output_*}` pattern so AnalyzerHub can surface results.
- [ ] Documentation updated (this guide + external docs if exposed to users).

Following the above steps keeps AnalyzerHub’s catalog cohesive: every tool advertises itself consistently, is auto-recoverable from natural-language tasks, and produces artefacts that downstream agents (Guardian and Scribe) can trace.
