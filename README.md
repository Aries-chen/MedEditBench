# Beyond Memorization: A Rigorous Evaluation Framework for Medical Knowledge Editing

This repository contains the code and dataset for **MedEditBench**, as proposed in the paper  
**["Beyond Memorization: A Rigorous Evaluation Framework for Medical Knowledge Editing"](https://arxiv.org/abs/2506.03490)**, accepted at EACL 2026.

![alt text](image/overview.png)
*Overview of proposed medical knowledge editing evaluation framework (MedEditBench).*


## 🔧 Requirements

To build the environment for the open-source [EasyEdit framework](https://github.com/zjunlp/EasyEdit), please run:

```bash
pip install -r requirements.txt
````


## 📚 Medical QA Datasets

We use the following datasets to construct `MedMCQA_edit` and `MedExQA_edit`.

* MedMCQA: [https://github.com/medmcqa/medmcqa](https://github.com/medmcqa/medmcqa)
* MedExQA: [https://github.com/knowlab/MedExQA](https://github.com/knowlab/MedExQA)

We have provided the medical knowledge editing datasets in `./MedEditBench/data/`. 

You can also construct `MedMCQA_edit` and `MedExQA_edit` from scratch, please run:

```bash
cd ./MedEditBench/code/
bash construct_dataset.sh
```

## 🧠 Medical Knowledge Editing

To run the medical knowledge editing procedure, please execute:

```bash
cd ./MedEditBench/code/
bash run_editing.sh
```

For details of the editing and evaluation process, see:

```
./MedEditBench/code/run_editing.py
./MedEditBench/code/compute_post_edit_metrics.py
```

---

### 📚 Citation

If you use this repository or find it helpful, please consider citing our work:

```bibtex
@article{chen2025beyond, 
  title={Beyond Memorization: A Rigorous Evaluation Framework for Medical Knowledge Editing},
  author={Chen, Shigeng and Luo, Linhao and Qiu, Zhangchi and Cao, Yanan and Yang, Carl and Pan, Shirui},
  journal={arXiv preprint arXiv:2506.03490}, 
  year={2025}
}