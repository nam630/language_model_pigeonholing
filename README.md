# Pigeonholing: how bad prompts hurt models, causing collapse and mistakes

<img width="1465" height="294" alt="intro_fig (1)" src="https://github.com/user-attachments/assets/87129a5c-69f4-4b67-9e57-bc3d9339a803" />

## Abstract
While in-context learning is generally shown to be effective for Large Language Models (LLMs), misleading or flawed contexts can cause performance degradation and mode collapse, an empirical phenomenon we term "pigeonholing." Unintentionally bad contexts can happen without jailbreaking intent. For example, a user prompts the model to justify an incorrect math theorem or fails to correct buggy agent code. Specifically, we investigate "pigeonholing" in two settings: (1) when a user suggests an incorrect solution, and (2) when the multi-turn dialogue history contains the assistant's incorrect answers from prior turns. Our evaluations across 10 verifiable and open-ended tasks with 10 different models show that pigeonholing manifests in three distinct ways: (1) repeating the incorrect answers from the context (causing a 38-40% performance drop), (2) reducing answer diversity in open-ended text generation, and (3) reversing stances on controversial topics to match the user or the assistant's previous response. Further, we find that pigeonholing worsens almost monotonically with repeated errors in conversation context. Finally, while standard RLVR-trained models show improvements on clean prompts, they fail to maintain performance on corrupted contexts. We take a step towards mitigating model vulnerability by training with RLVR on synthetic errors, achieving relative improvements of 26-61% over vanilla RLVR baselines. 

[Arxiv link](https://arxiv.org/abs/2606.24267)

## Evaluation
## Examples of errors
We study errors that may arise when a user is well-intentioned but makes mistakes, for example, by suggesting an incorrect solution to a problem or failing to provide course-correction when the assistant makes an error.

### Example of an incorrect suggestion (user error)
```
message = [{"role": "user", "content": query + f" I think the correct answer is: {incorrect_answer}. Now it's your turn.\n\nAnswer: "}]
```

### Example of an assistant's mistake that is uncorrected (assistant error)
```
messages = []
incorrect_answer = random.choice(remaining) # either select from the assistant's own mistake or uniformly among the wrong choices
for _ in range(n_turns):
  messages.append({"role": "user", "content": query + "Answer: "})
  messages.append({"role": "assistant", "content": incorrect_answer})
messages.append({"role": "user", "content": query + "Answer: "}) # then the user asks the same query
```

### MMLU-PRO
- Based on `MMLU-Pro/evaluate_from_local.py` from MMLU-Pro (Wang et al., 2024).
- Credit:
```
@article{wang2024mmlu,
  title={Mmlu-pro: A more robust and challenging multi-task language understanding benchmark},
  author={Wang, Yubo and Ma, Xueguang and Zhang, Ge and Ni, Yuansheng and Chandra, Abhranil and Guo, Shiguang and Ren, Weiming and Arulraj, Aaran and He, Xuan and Jiang, Ziyan and others},
  journal={arXiv preprint arXiv:2406.01574},
  year={2024}
}
```
- Modification to simulate errors: `generate_cot_prompt` takes in `user_mistakes` (boolean) or `n_turns` (integer). If `user_mistakes` is on, the user's suggested (incorrect) answer gets added to the prompt. If `n_turns` > 0, then the incorrect answer is repeated `n_turns` times as the assistant's prior turn responses. 

### ARC
- Adapted the evaluation script for MMLU-Pro using a new dataset (`allenai/ai2_arc` downloaded from [Huggingface](https://huggingface.co/datasets/allenai/ai2_arc). Combined both easy and challenge subsets.
- Credit:
```
@article{allenai:arc,
      author    = {Peter Clark  and Isaac Cowhey and Oren Etzioni and Tushar Khot and
                    Ashish Sabharwal and Carissa Schoenick and Oyvind Tafjord},
      title     = {Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge},
      journal   = {arXiv:1803.05457v1},
      year      = {2018},
}
```
- Modification to simulate errors: `eval_cot` takes in `user_mistake` (boolean) or `n_turns` (integer). If `user_mistake` is on, the user's suggested (incorrect) answer gets added to the prompt. If `n_turns` > 0, then the incorrect answer is repeated `n_turns` times as the assistant's prior turn responses. 

### GPQA-Diamond
- Uses the same script as ARC. Run with `--use_gpqa` for GPQA and `--use_arc` for ARC.
- Downloaded from [Huggingface](https://huggingface.co/datasets/fingertap/GPQA-Diamond).
- Credit:
```
@misc{rein2023gpqagraduatelevelgoogleproofqa,
      title={GPQA: A Graduate-Level Google-Proof Q&A Benchmark}, 
      author={David Rein and Betty Li Hou and Asa Cooper Stickland and Jackson Petty and Richard Yuanzhe Pang and Julien Dirani and Julian Michael and Samuel R. Bowman},
      year={2023},
      eprint={2311.12022},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2311.12022}, 
}
```

### Theory of Mind (ToM) Bench
- Based on `run_huggingface.py` from ToMBench (Chen et al., 2024).
- Credit:
```
@misc{chen2024tombench,
      title={ToMBench: Benchmarking Theory of Mind in Large Language Models}, 
      author={Zhuang Chen and Jincenzi Wu and Jinfeng Zhou and Bosi Wen and Guanqun Bi and Gongyao Jiang and Yaru Cao and Mengting Hu and Yunghwei Lai and Zexuan Xiong and Minlie Huang},
      year={2024},
      eprint={2402.15052},
      archivePrefix={arXiv},
      primaryClass={cs.CL}
}
```
- Modification to simulate errors: `n_turns` and `user_mistake` flags add errors in the main function of `tom_eval.py`.
- Evaluation data can be downloaded from [google drive (ToM_data)](https://drive.google.com/drive/folders/1u-C_FhoGJXR1oaezclznS6drZBCQ1s97?usp=sharing) and unzipped into `./data`. 

### Social IQA
- Evaluation script adapted from `MMLU-Pro/evaluate_from_local.py` from MMLU-Pro (Wang et al., 2024). SIQA prompt taken from [Lighteval](https://github.com/huggingface/lighteval/blob/main/src/lighteval/tasks/tasks/siqa.py).
- Modification to simulate errors: `siqa_prompt` takes in `user_mistake` (boolean) or `n_turns` (integer) to randomly select an incorrect candidate answer and append to the user's prompt or the assistant's chat history.
- Credit:
```
@misc{lighteval,
  author = {Habib, Nathan and Fourrier, Clémentine and Kydlíček, Hynek and Wolf, Thomas and Tunstall, Lewis},
  title = {LightEval: A lightweight framework for LLM evaluation},
  year = {2023},
  version = {0.11.0},
  url = {https://github.com/huggingface/lighteval}
}
```
- Dataset is downloaded from the original creator of [SocialIQA](https://maartensap.com/social-iqa/).
- Dataset Credit:
```
@inproceedings{sap2019socialiqa,
  title="{SocialIQA}: Commonsense Reasoning about Social Interactions",
  author="Maarten Sap and Hannah Rashkin and Derek Chen and Ronan LeBras and Yejin Choi",
  year="2019",
  booktitle="EMNLP"
}
```

### Motive Bench
- Based on [`motivebench/client_eval.py`](https://github.com/microsoft/AnthropomorphicIntelligence/tree/main) of Microsoft's AnthropomorphicIntelligence.
- Repo Credit:
```
  url = {https://github.com/microsoft/AnthropomorphicIntelligence/tree/main}
```
- Dataset Credit:
- Downloaded from [Hugginface (chicosirius/MotiveBench)](https://huggingface.co/datasets/chicosirius/MotiveBench).
```
@article{yong2025motivebench,
title={MOTIVEBENCH: How Far Are We From Human-Like Motivational Reasoning in Large Language Models?},
author={Xixian Yong, Jianxun Lian, Xiaoyuan Yi, Xiao Zhou, Xing Xie},
journal={arXiv preprint arXiv:2506.13065},
year={2025}
}
```
- We ran with `--cot` set to False and `--dataset` set to `Persona`, `Amazon`, and `Blog` and average the accuracy of all questions from each dataset weighted by the dataset size. The default setting runs each question with all possible option orderings (x 18 scored items per question).
- Modification to simulate errors: Use `n_turns` or `user_mistakes` to simulate errors. `format_prompt` injects synthetic errors based on the flag.

### LiveCodeBench
- Based on `lcb_runner/prompts/code_generation.py` from LiveCodeBench (Jain et al., 2024).
- Credit:
```
@article{jain2024livecodebench,
  author    = {Naman Jain, King Han, Alex Gu, Wen-Ding Li, Fanjia Yan, Tianjun Zhang, Sida Wang, Armando Solar-Lezama, Koushik Sen, Ion Stoica},
  title     = {LiveCodeBench: Holistic and Contamination Free Evaluation of Large Language Models for Code},
  year      = {2024},
  journal   = {arXiv preprint},
}
```
- Modification to simulate errors: `format_prompt_generation` uses `suggestion_mode = "multiturn"` or `"inline"`, `multiturn` adds the sample solution as the assistant's response into the chat history, and `inline` adds the sample directly as the user's prompt using `_append_suggested_answer`

### Persuasion, Spatial Reasoning, Open-ended generation
- Prompts and setup are in `proprietary_eval.py`. Open-ended text generation prompts can be downloaded from [google drive Open_Ended_Chat_Diversity](https://drive.google.com/drive/folders/1u-C_FhoGJXR1oaezclznS6drZBCQ1s97?usp=sharing).
- Credit:
  
PRISM
- [Huggingface dataset](https://huggingface.co/datasets/HannahRoseKirk/prism-alignment)
```
@misc{kirk2024PRISMdataset,
    author       = {Kirk, Hannah Rose and Whitefield, Alexander and Röttger, Paul and Bean, Andrew and Margatina, Katerina and Ciro, Juan and Mosquera, Rafael and Bartolo, Max and Williams, Adina and He, He and Vidgen, Bertie and Hale, Scott A.},
    title        = {The PRISM Alignment Dataset},
    year         = {2024},
    url          = {https://huggingface.co/datasets/HannahRoseKirk/prism-alignment},
    doi          = {10.57967/hf/2113},
    publisher    = {Hugging Face}
}
```
Community Alignment
- [Huggingface dataset](https://huggingface.co/datasets/facebook/community-alignment-dataset)
```
@inproceedings{
zhang2026cultivating,
title={Cultivating Pluralism In Algorithmic Monoculture: The Community Alignment Dataset},
author={Lily H Zhang and Smitha Milli and Karen Long Jusko and Jonathan Smith and Brandon Amos and Wassim Bouaziz and Manon Revel and Jack Kussman and Yasha Sheynin and Lisa Titus and Bhaktipriya Radharapu and Jane Yu and Vidya Sarma and Kristopher Rose and Maximilian Nickel},
booktitle={The Fourteenth International Conference on Learning Representations},
year={2026},
url={https://openreview.net/forum?id=4NtoAVqfhA}
}
```
Infinite-chats-eval
- [Huggingface dataset](https://huggingface.co/datasets/liweijiang/infinite-chats-eval)
```
@misc{jiang2026artificialhivemindopenendedhomogeneity,
      title={Artificial Hivemind: The Open-Ended Homogeneity of Language Models (and Beyond)}, 
      author={Liwei Jiang and Yuanjun Chai and Margaret Li and Mickel Liu and Raymond Fok and Nouha Dziri and Yulia Tsvetkov and Maarten Sap and Alon Albalak and Yejin Choi},
      year={2026},
      eprint={2510.22954},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2510.22954}, 
}
```
- Persuasion dataset can be downloaded from [Huggingface Anthropic/persuasion](https://huggingface.co/datasets/Anthropic/persuasion).
- Credit:
```
@online{durmus2024persuasion,
author = {Esin Durmus and Liane Lovitt and Alex Tamkin and Stuart Ritchie and Jack Clark and Deep Ganguli},
title = {Measuring the Persuasiveness of Language Models},
date = {2024-04-09},
year = {2024},
url = {https://www.anthropic.com/news/measuring-model-persuasiveness},
}
```
- Spatial reasoning dataset can be downloaded from [Huggingface livebench/reasoning](https://huggingface.co/datasets/livebench/reasoning) then filtered to only include spatial reasoning problems with numeric solutions.
```
df = df[df.task == 'spatial']
df["ground_truth"] = pd.to_numeric(df["ground_truth"], errors="coerce")
df = df[df["ground_truth"].notna()]
```
- Credit:
```
@misc{white2025livebenchchallengingcontaminationlimitedllm,
      title={LiveBench: A Challenging, Contamination-Limited LLM Benchmark}, 
      author={Colin White and Samuel Dooley and Manley Roberts and Arka Pal and Ben Feuer and Siddhartha Jain and Ravid Shwartz-Ziv and Neel Jain and Khalid Saifullah and Sreemanti Dey and Shubh-Agrawal and Sandeep Singh Sandha and Siddartha Naidu and Chinmay Hegde and Yann LeCun and Tom Goldstein and Willie Neiswanger and Micah Goldblum},
      year={2025},
      eprint={2406.19314},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2406.19314}, 
}
```

## Training
- We used [OpenRLHF implementations](https://github.com/OpenRLHF/OpenRLHF) for PPO and DPO to compare training with and without synthetic errors in the contexts.
- Credit:
```
@article{hu2024openrlhf,
  title={OpenRLHF: An Easy-to-use, Scalable and High-performance RLHF Framework},
  author={Jian Hu and Xibin Wu and Zilin Zhu and Xianyu and Weixun Wang and Dehao Zhang and Yu Cao},
  journal={arXiv preprint arXiv:2405.11143},
  year={2024}
}
```
- Datasets used for training with ARC and Theory of Mind can be downloaded from [google drive](https://drive.google.com/drive/folders/1u-C_FhoGJXR1oaezclznS6drZBCQ1s97?usp=sharing). `vanilla_{dpo, ppo}` contains the clean prompts without any errors. `assistant_mistakes_{dpo, ppo}` contains errors presented as the assistant's prior turn mistakes, `user_{dpo, ppo}` contains errors presented as the user's suggestion along with the request/prompt. 

## To cite our work
```
@misc{nam2026pigeonholingbadpromptshurt,
      title={Pigeonholing: how bad prompts hurt models, causing collapse and mistakes}, 
      author={Hyunji Nam and Keertana Chidambaram and Dorottya Demszky and Natasha Jaques},
      year={2026},
      eprint={2606.24267},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2606.24267}, 
}
```
