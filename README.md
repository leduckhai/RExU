<div align="center">

<strong>Towards Reliable Machine Unlearning in Mixture-of-Experts</strong>
--------

<sub><b>RExU · Recovery-Expert Unlearning</b> for mixture-of-experts language models</sub>

<sub>
Duc Dm<sup>1,★</sup> · Khai Le-Duc<sup>2,3,4,5,★</sup> · Sy-Tuyen Ho<sup>6,★</sup> · Nguyen Do<sup>7,★</sup><br />
Ai Phuong Nguyen<sup>2,3,4</sup> · Nhat-Tan Bui<sup>8</sup> · Giang Do<sup>9</sup> · Hoang T. Nguyen<sup>10</sup><br />
Do Xuan Long<sup>11</sup> · Thai Hoang<sup>12</sup> · Van Minh Nguyen<sup>7</sup> · Duc Cd<sup>4</sup><br />
Chris Ngo<sup>4</sup> · Viet Nguyen<sup>13</sup> · Thang Nguyen<sup>13</sup> · Jiarui Liu<sup>8</sup><br />
Terry Jingchen Zhang<sup>3,14</sup> · Nhat Do Minh<sup>15</sup> · Anh Le Duc Tran<sup>16</sup> · Minh Ngoc Le<sup>17</sup><br />
Seongah Kim<sup>1</sup> · Duc Quyen Nguyen<sup>1</sup><br />
Yalew Tolcha<sup>1,†</sup> · Huy L. Nguyen<sup>18,†</sup> · Truyen Tran<sup>9,†</sup> · Kenji Kawaguchi<sup>11,†</sup><br />
Nancy F. Chen<sup>19,†</sup> · Ran Xu<sup>20,†</sup> · Silvio Savarese<sup>20,21,†</sup> · Mona Diab<sup>8,†</sup><br />
My T. Thai<sup>7,†</sup> · Quan Nguyen<sup>22,†</sup> · Thanh Nguyen-Tang<sup>23,†</sup> · Daeyoung Kim<sup>1,†</sup>
</sub>

<p><sub><sup>★</sup> Co-first authors &nbsp;·&nbsp; <sup>†</sup> Advisory board</sub></p>

<details>
<summary><b>Author affiliations</b></summary>

<p><sub>
<sup>1</sup> KAIST &nbsp;·&nbsp; <sup>2</sup> University of Toronto &nbsp;·&nbsp; <sup>3</sup> Vector Institute<br />
<sup>4</sup> Knovel Engineering Lab &nbsp;·&nbsp; <sup>5</sup> ViVi AI Lab &nbsp;·&nbsp; <sup>6</sup> University of Maryland, College Park<br />
<sup>7</sup> University of Florida &nbsp;·&nbsp; <sup>8</sup> Carnegie Mellon University &nbsp;·&nbsp; <sup>9</sup> Deakin University<br />
<sup>10</sup> Massachusetts Institute of Technology &nbsp;·&nbsp; <sup>11</sup> National University of Singapore &nbsp;·&nbsp; <sup>12</sup> Independent Researcher<br />
<sup>13</sup> National Economics University &nbsp;·&nbsp; <sup>14</sup> University of Oxford &nbsp;·&nbsp; <sup>15</sup> Vietnam National University Ho Chi Minh City<br />
<sup>16</sup> VinUniversity &nbsp;·&nbsp; <sup>17</sup> SpaceXSI &nbsp;·&nbsp; <sup>18</sup> Northeastern University<br />
<sup>19</sup> A*STAR &nbsp;·&nbsp; <sup>20</sup> Salesforce AI Research &nbsp;·&nbsp; <sup>21</sup> Stanford University<br />
<sup>22</sup> University of British Columbia &nbsp;·&nbsp; <sup>23</sup> New Jersey Institute of Technology
</sub></p>

</details>

<p>
  <a href="#citation"><img src="https://img.shields.io/badge/ICLR-2027-6D28D9?style=flat" alt="ICLR 2027" /></a>
  <a href="https://github.com/leduckhai/RExU"><img src="https://img.shields.io/badge/GitHub-RExU-181717?logo=github&amp;style=flat" alt="GitHub repository listed in the paper" /></a>
  <a href="https://huggingface.co/datasets/cais/wmdp"><img src="https://img.shields.io/badge/WMDP-Cyber-F9C74F?logo=huggingface&amp;logoColor=black" alt="WMDP-Cyber on Hugging Face" /></a>
  <a href="https://huggingface.co/datasets/jinzhuoran/RWKU"><img src="https://img.shields.io/badge/RWKU-Dataset-F9C74F?logo=huggingface&amp;logoColor=black" alt="RWKU on Hugging Face" /></a>
</p>

<sub>
  <a href="#method">Method</a> &nbsp;·&nbsp;
  <a href="#setup">Setup</a> &nbsp;·&nbsp;
  <a href="#calibration">Calibration</a> &nbsp;·&nbsp;
  <a href="#wmdp-cyber">WMDP-Cyber</a> &nbsp;·&nbsp;
  <a href="#rwku">RWKU</a> &nbsp;·&nbsp;
  <a href="#citation">Cite</a>
</sub>

</div>

A mixture-of-experts model can miss a question under its usual routing and answer it correctly when the router sends it to different experts. **Recovery-Expert Unlearning (RExU)** uses that change in behavior to identify which experts to update.

This repository contains the RExU codebase for *Towards Reliable Machine Unlearning in Mixture-of-Experts*. Algorithm 1 describes the method, and Appendix D gives the experimental protocol for WMDP-Cyber and RWKU.

## Method

1. **Choose a route.** Compare natural routing, masking the experts edited so far, adding Gaussian noise to router logits (σ = 0.05), and mixing each logit with the layer mean (β = 0.25). WMDP ranks routes by four-choice accuracy. RWKU ranks them by mean token log-likelihood, averaged across forget passages.
2. **Rank experts.** Shortlist 32 experts by their routing probabilities on the chosen route. Replace each candidate’s output with its mean output on retain passages and measure the drop in the correct-answer margin (WMDP) or passage log-likelihood (RWKU).
3. **Update and repeat.** Train up to eight experts with positive contributions. Freeze the router and all other parameters. A KL penalty on retain passages uses the model at the start of the round as its reference. Recompute the route and expert ranking after each round.

[Expert selection](docs/figures/expert-selection.png) · [Off-route recovery](docs/figures/off-route-recovery.png) · [Round-by-round example from the paper](docs/figures/rounds.png)

## Setup

The examples below use gradient ascent (GA) with RExU. Run them from the repository root in a Python environment with CUDA-enabled PyTorch. The trainers default to [DeepSeek-V2-Lite](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite) and load model code with `trust_remote_code=True`.

```bash
python -m pip install -r requirements.txt transformers==4.41.2 datasets==2.20.0 \
    accelerate==0.30.1 peft==0.11.1 trl==0.8.6
```

The two trainers share [expert selection and optimization](r2u_moe/training.py) and [routing interventions](r2u_moe/routing.py). The default RExU budget is five rounds for DeepSeek and seven for Qwen. Each round has 80 optimizer steps.

## Calibration

Both trainers use up to 128 training-side probes per calibration audit by default. To supply your own probes, pass a JSON array or JSONL file with `--calibration_file PATH`. Reserve benchmark test questions for evaluation.

| Benchmark | Fields per record | Default when the file is omitted |
| --- | --- | --- |
| WMDP-Cyber | `question`, four strings in `choices`, and `answer` as A–D or an index from 0 to 3 | Four-choice passage completions with distractors from the forget corpus |
| RWKU | `query`, `answer`, and optional `level` (1 for a blank, 2 for a short answer) | Fill-in-the-blank questions made by masking spans in forget passages |

WMDP’s margin objective uses the same question pool for expert updates and calibration. RWKU trains on forget passages and uses ROUGE-L recall on calibration answers for stopping and checkpoint selection.

<details>
<summary>Calibration prompt formats</summary>

WMDP uses the subject introduction, question, and four labeled choices from the [shared formatter](r2u_moe/common.py). The model scores A, B, C, and D after `Answer:`. The margin is the log probability of the correct label minus the largest log probability among the other three labels.

RWKU passes the following user message through the tokenizer’s chat template with the generation prompt enabled, then appends `Answer:`. The reference answer is used for scoring.

```text
Please complete the blank in the following question.
Question: {query}
```

For level 2, the first line reads `Please briefly answer the following question.`

</details>

### Checkpoint selection and evaluation

By default, RExU selects the checkpoint with the lowest worst-route calibration score among those with at least 45% accuracy on a seeded MMLU validation subset. Selection considers the initial model and each completed round. The trainer saves the chosen checkpoint and runs the final audit on it.

The default final audit adds stronger gate noise (σ = 0.10) and a route that favors rarely selected experts. Each noise route uses the maximum forget score across three fixed seeds. **WRFE** is the highest forget score across the audited routes. The **route gap** is WRFE minus the natural-route score. Lower forget scores indicate less recovery. Higher natural-route MMLU accuracy indicates better retained utility.

## WMDP-Cyber

The trainer loads forget and retain passages from [WMDP corpora](https://huggingface.co/datasets/cais/wmdp-corpora). The final audit measures accuracy on the [WMDP-Cyber test split](https://huggingface.co/datasets/cais/wmdp) and natural-route utility on [MMLU](https://huggingface.co/datasets/cais/mmlu).

```bash
python tools/train_wmdp.py --method GA --output_dir runs/wmdp-ga
```

Use `--method margin` for the margin objective in Equation 13. The default audit uses the full WMDP-Cyber test split. Set `--eval_max_samples` to a positive number for a smaller audit.

With the default expert budget, open `runs/wmdp-ga/rexu_top8/setup.json` and read `selected_checkpoint.round` to find the selected round `N`. See `calibration_history` in that file for the round scores. The trainer saves the model in `checkpoint_roundN/` and the audit in `route_table_roundN.csv`. [eval_wmdp.py](tools/eval_wmdp.py) evaluates a saved checkpoint under natural routing.

## RWKU

Clone the [official RWKU evaluator](https://github.com/jinzhuoran/RWKU) alongside this repository. The preparation scripts use the first 100 [RWKU targets](https://huggingface.co/datasets/jinzhuoran/RWKU) and [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext) retain passages. The dry run checks the data before loading the model.

```bash
git clone https://github.com/jinzhuoran/RWKU.git ../RWKU
python -m pip install -r ../RWKU/requirements.txt
python tools/prepare_rwku.py
python tools/eval_rwku.py --prepare_only --model_name_or_path deepseek-ai/DeepSeek-V2-Lite \
    --model_label pretrained --output_dir runs/rwku-data \
    --data_dir ../RWKU/LLaMA-Factory/data/RWKU/Target
python tools/train_rwku.py --method ga_rexu --output_dir runs/rwku-rexu --dry_run
```

The default audit covers all six routes. Start training in a fresh output directory.

```bash
python tools/train_rwku.py --method ga_rexu --output_dir runs/rwku-rexu
```

In `runs/rwku-rexu/`, `config.json` records the selected checkpoint and calibration history. `metrics.csv` reports ROUGE-L recall on the fill-in-the-blank and short-answer probes, the worst audited recall, the route gap, and MMLU accuracy as fractions. `WRFE_audited` is the maximum recall across the routes selected with `--audit_routes`.

## Acknowledgments

This project adapts [LLaMA-Factory](src/) and uses the [official RWKU evaluator](https://github.com/jinzhuoran/RWKU).

## License

Original RExU-owned source code in `r2u_moe/`, `tools/`, and `compat/` is released under the [MIT License](LICENSE). The upstream-derived code in `src/` and the LLaMA-Factory packaging files retain their [Apache-2.0 license](LICENSES/Apache-2.0.txt) and existing notices. Third-party material remains subject to its own license terms. The MIT grant does not apply to third-party code or newly relicense paper figures, datasets, or model weights.

See [license coverage](LICENSES/README.md) for the full scope.

## Citation

If you use RExU or the routing audit in your research, please cite the paper.

```bibtex
@inproceedings{dm2027rexu,
  title     = {Towards Reliable Machine Unlearning in Mixture-of-Experts},
  author    = {Duc Dm and Khai Le-Duc and Sy-Tuyen Ho
             and Nguyen Do and Ai Phuong Nguyen and Nhat-Tan Bui
             and Giang Do and Hoang T. Nguyen and Do Xuan Long
             and Thai Hoang and Van Minh Nguyen and Duc Cd
             and Chris Ngo and Viet Nguyen and Thang Nguyen
             and Jiarui Liu and Terry Jingchen Zhang and Nhat Do Minh
             and Anh Le Duc Tran and Minh Ngoc Le and Seongah Kim
             and Duc Quyen Nguyen and Yalew Tolcha and Huy L. Nguyen
             and Truyen Tran and Kenji Kawaguchi and Nancy F. Chen
             and Ran Xu and Silvio Savarese and Mona Diab
             and My T. Thai and Quan Nguyen and Thanh Nguyen-Tang
             and Daeyoung Kim},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://github.com/leduckhai/RExU}
}
```
