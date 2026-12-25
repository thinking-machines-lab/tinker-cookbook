# Direct Preference Optimization

Please check our [doc](https://tinker-docs.thinkingmachines.ai/cookbook/preferences/dpo-guide/) for background on DPO.

Here is an example command:
```
python -m tinker_cookbook.recipes.preference.dpo.train \
    model_name=thinkingmachines/Inkling-2-Mini-Base \
    dataset=hhh \
    renderer=tml_renderers.renderers:Inkling2RoleColon \
    learning_rate=1e-5 \
    dpo_beta=0.1
```

After 50 training steps, the final logged step should look like:
```
             Step 49 (0-indexed)
┏━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━┓
┃ Metric                ┃ Value          ┃
┡━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━┩
│ accuracy              │ 0.484252       │
│ batch_time            │ 53.474869      │
│ chosen_reward         │ 0.001966       │
│ clock_cycle:unique    │ 4615136.000000 │
│ dpo_loss              │ 0.704496       │
│ epoch                 │ 0              │
│ learning_rate         │ 0.000000       │
│ loss:sum              │ 0.704496       │
│ margin                │ -0.016232      │
│ num_pairs             │ 254            │
│ num_tokens            │ 113633         │
│ progress              │ 0.980000       │
│ rejected_reward       │ 0.018199       │
│ test/nll              │ 1.655777       │
│ time/evals            │ 23.823420      │
│ time/get_batch        │ 0.114482       │
│ time/get_ref_logprobs │ 2.959605       │
│ time/run_evaluator    │ 23.819492      │
│ time/step             │ 26.576518      │
│ time/total            │ 53.474869      │
└───────────────────────┴────────────────┘
```
