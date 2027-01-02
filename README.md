[![Maintenance](https://img.shields.io/badge/Maintained%3F-yes-green.svg)](https://GitHub.com/Naereen/StrapDown.js/graphs/commit-activity) [![PR's Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg?style=flat)](http://makeapullrequest.com) [![Awesome](https://cdn.rawgit.com/sindresorhus/awesome/d7305f38d29fed78fa85652e3a63e154dd8e8829/media/badge.svg)](https://github.com/sindresorhus/awesome) [![MMOT](https://img.shields.io/badge/Paper-MMOT-2b9348.svg?logo=arXiv)](https://arxiv.org/abs/2405.14200)
# [Awesome Multi-modal Object Tracking](https://arxiv.org/abs/2405.14200) 

<div align="center">
<img src="https://github.com/983632847/Awesome-Multimodal-Object-Tracking/blob/main/MMOT.png" width="600">

------
<p align="center">
</p>
</div>

> **A Comprehensive Survey: Awesome Multi-modal Object Tracking.** Chunhui Zhang, Li Liu, Hao Wen, Xi Zhou, Yanfeng Wang. [[paper](https://arxiv.org/abs/2405.14200)] [[homepage](https://github.com/983632847/Awesome-Multimodal-Object-Tracking)][[中文解读](https://zhuanlan.zhihu.com/p/699538389)] 

> **<p align="justify"> Abstract:** *Multi-modal object tracking (MMOT) is an emerging field that combines data from various modalities, \eg vision (RGB), depth, thermal infrared, event, language and audio, to estimate the state of an arbitrary object in a video sequence. It is of great significance for many applications such as autonomous driving and intelligent surveillance. In recent years, MMOT has received more and more attention. However, existing MMOT algorithms mainly focus on two modalities (\eg RGB+depth, RGB+thermal infrared, and RGB+language). To leverage more modalities, some recent efforts have been made to learn a unified visual object tracking model for any modality. Additionally, some large-scale multi-modal tracking benchmarks have been established by simultaneously providing more than two modalities, such as vision-language-audio (\eg WebUAV-3M) and vision-depth-language (\eg UniMod1K). To track the latest progress in MMOT, we conduct a comprehensive investigation in this report. Specifically, we first divide existing MMOT tasks into five main categories, \ie RGBL tracking, RGBE tracking, RGBD tracking, RGBT tracking, and miscellaneous (RGB+X), where X can be any modality, such as language, depth, and event. Then, we analyze and summarize each MMOT task, focusing on widely used datasets and mainstream tracking algorithms based on their technical paradigms (\eg self-supervised learning, prompt learning, knowledge distillation, generative models, and state space models). Finally, we maintain a continuously updated paper list for MMOT at [this https URL](https://github.com/983632847/Awesome-Multimodal-Object-Tracking).* </p>

> **Awesome MMOT:** A continuously updated project to track the latest progress in multi-modal object tracking (MMOT). This project focuses solely on single-object tracking. If this repository can bring you some inspiration, we would feel greatly honored. If you have any suggestions, please feel free to contact: [andyzhangchunhui@gmail.com](andyzhangchunhui@gmail.com).

> **UPDATE:** Our survey covers common paradigms of multi-modal object tracking, including RGBL, RGBE, RGBD, RGBT, RGB-Sonar, RGB-NIR, miscellaneous (RGB+X) tracking, Embodied Visual Tracking (EVT), and Hyperspectral Object Tracking (HOT).<br>

### We welcome researchers to submit pull requests and become contributors to this project.
### If you like our project, please give us a star ⭐ on this GitHub.

<p align="center">
<img src="https://github.com/983632847/Awesome-Multimodal-Object-Tracking/blob/main/Main_MMOT_Paradigms.png" width="600px"/>  
</p>

## :fire: Awesome Visual Object Tracking (VOT) Project is at [Awesome-VOT](https://github.com/983632847/Awesome-Multimodal-Object-Tracking/tree/main/Awesome_Visual_Object_Tracking).

## :collision: Highlights
![Last Updated](https://badgen.net/github/last-commit/983632847/Awesome-Multimodal-Object-Tracking?icon=github&label=last%20updated&color=blue)
- 2026.12.28: The Paper of U3-RGBT was Online ([arXiv](https://arxiv.org/abs/2612.44408), [Project](https://github.com/983632847/Awesome-Multimodal-Object-Tracking)).
- 2026.04.03: We Released WebUAV-3M dataset on ([ScienceDB](https://www.scidb.cn/detail?dataSetId=ac5c6e585d4f44469d89e45699a4e8a5&version=V1)).
- 2026.01.23: We Released UAV-Anti-UAV dataset V1.5 with both Training and Test Sets Available ([Project](https://github.com/983632847/Awesome-Multimodal-Object-Tracking/tree/main/UAV-Anti-UAV)).
- 2025.12.08: The Paper of UAV-Anti-UAV & MambaSTS was Online ([arXiv](https://arxiv.org/abs/2512.07385)).
- 2025.04.28: The Paper of UW-COT220 & VL-SAM2 was Accepted by CVPR 2025 Workshop ([arXiv](https://arxiv.org/abs/2409.16902), [Outstanding Paper](https://www.cv4animals.com/home)).
- 2025.04.02: We Released UW-COT220 & VL-SAM2, with both Training and Testing Code Available ([Project](https://github.com/983632847/Awesome-Multimodal-Object-Tracking/tree/main/UW-COT220)).
- 2025.04.02: The Paper of VL-SOT500 & COST was Online ([arXiv](https://arxiv.org/abs/2504.01321), [Project](https://github.com/983632847/Awesome-Multimodal-Object-Tracking/tree/main/VL-SOT500)).
- 2025.02.28: Awesome Visual Object Tracking Project Started at [Awesome-VOT](https://github.com/983632847/Awesome-Multimodal-Object-Tracking/tree/main/Awesome_Visual_Object_Tracking).
- 2025.01.20: The Technical Report for UW-COT220 & VL-SAM2 was Updated ([arXiv](https://arxiv.org/abs/2409.16902), [知乎](https://zhuanlan.zhihu.com/p/19568835256)).
- 2024.09.26: The WebUOT-1M was Accepted by NeurIPS 2024, and its Extended Version, UW-COT220, was Online ([arXiv](https://arxiv.org/abs/2409.16902)).
- 2024.05.30: The Paper of WebUOT-1M was Online ([arXiv](https://arxiv.org/abs/2405.19818)).
- 2024.05.24: The Report of Awesome MMOT Project was Online ([arXiv](https://arxiv.org/abs/2405.14200), [知乎](https://zhuanlan.zhihu.com/p/699538389)).
- 2024.05.20: Awesome MMOT Project Started.


## Contents

- [Survey](#survey)
- [Embodied Visual Tracking](#embodied-visual-tracking)
  - [Datasets](#datasets)
  - [Papers](#papers)
- [Vision-Language Tracking (RGBL Tracking)](#vision-language-tracking)
  - [Datasets](#datasets)
  - [Papers](#papers)
- [RGBE Tracking](#rgbe-tracking)
  - [Datasets](#datasets)
  - [Papers](#papers)
- [RGBD Tracking](#rgbd-tracking)
  - [Datasets](#datasets)
  - [Papers](#papers)
- [RGBT Tracking](#rgbt-tracking)
  - [Datasets](#datasets)
  - [Papers](#papers)
- [Miscellaneous (RGB+X)](#miscellaneous)
  - [Datasets](#datasets)
  - [Papers](#papers)
- [Hyperspectral Object Tracking](#hyperspectral-object-tracking)
  - [Datasets](#datasets)
  - [Papers](#papers)
- [Others (RGBNIR, RGBS, etc)](#others)
- [Awesome Repositories for MMOT](#awesome-repositories-for-mmot)
  

## :fire: Citation

If you find our work useful in your research, please consider citing:
```
@article{zhang2024awesome,
  title={Awesome Multi-modal Object Tracking},
  author={Zhang, Chunhui and Liu, Li and Wen, Hao and Zhou, Xi and Wang, Yanfeng},
  journal={arXiv preprint arXiv:2405.14200},
  year={2024}
}
```


## Survey
:boom:**Awesome MMOT:** Chunhui Zhang, Li Liu, Hao Wen, Xi Zhou, Yanfeng Wang.<br />
  "Awesome Multi-modal Object Tracking." ArXiv (2024).
  [[Paper](https://arxiv.org/abs/2405.14200)] 
  [[MMOT Project](https://github.com/983632847/Awesome-Multimodal-Object-Tracking)]

- Pengyu Zhang, Dong Wang, Huchuan Lu.<br />
  "Multi-modal Visual Tracking: Review and Experimental Comparison." ArXiv (2022).
  [[paper](https://arxiv.org/abs/2012.04176)] 

- Zhangyong Tang, Tianyang Xu, Xiao-Jun Wu.<br />
  "A Survey for Deep RGBT Tracking." ArXiv (2022).
  [[paper](https://arxiv.org/abs/2201.09296)] 

- Jinyu Yang, Zhe Li, Song Yan, Feng Zheng, Aleš Leonardis, Joni-Kristian Kämäräinen, Ling Shao.<br />
  "RGBD Object Tracking: An In-depth Review." ArXiv (2022).
  [[paper](https://arxiv.org/abs/2203.14134)] 

- Chenglong Li, Andong Lu, Lei Liu, Jin Tang.<br />
  "Multi-modal visual tracking: a survey. 多模态视觉跟踪方法综述" Journal of Image and Graphics.中国图象图形学报 (2023).
  [[paper](http://www.cjig.cn/html/2023/1/20230103.htm)] 

- Ou Zhou, Ying Ge, Zhang Dawei, and Zheng Zhonglong.<br />
  "A Survey of RGB-Depth Object Tracking. RGB-D 目标跟踪综述" Journal of Computer-Aided Design & Computer Graphics. 计算机辅助设计与图形学学报 (2024).
  [[paper](https://www.jcad.cn/cn/article/doi/10.3724/SP.J.1089.null.2023-00537)] 

- Zhang, ZhiHao and Wang, Jun and Zang, Zhuli and Jin, Lei and Li, Shengjie and Wu, Hao and Zhao, Jian and Bo, Zhang.<br />
  "Review and Analysis of RGBT Single Object Tracking Methods: A Fusion Perspective." ACM Transactions on Multimedia Computing, Communications and Applications (2024).
  [[paper](https://dl.acm.org/doi/pdf/10.1145/3651308)] 

- **MV-RGBT & MoETrack:** Zhangyong Tang, Tianyang Xu, Zhenhua Feng, Xuefeng Zhu, He Wang, Pengcheng Shao, Chunyang Cheng, Xiao-Jun Wu, Muhammad Awais, Sara Atito, Josef Kittler.<br />
  "Revisiting RGBT Tracking Benchmarks from the Perspective of Modality Validity: A New Benchmark, Problem, and Method." TIP (2025).
  [[paper](https://arxiv.org/abs/2405.00168)] 
  [[code](https://github.com/Zhangyong-Tang/MoETrack)]

- Xingchen Zhang and Ping Ye and Henry Leung and Ke Gong and Gang Xiao.<br />
  "Object fusion tracking based on visible and infrared images: A comprehensive review." Information Fusion (2024).
  [[paper](https://www.sciencedirect.com/science/article/pii/S1566253520302657)] 

- Mingzheng Feng and Jianbo Su.<br />
  "RGBT tracking: A comprehensive review." Information Fusion (2024).
  [[paper](https://www.sciencedirect.com/science/article/pii/S1566253524002707)] 

- Zhang, Haiping and Yuan, Di and Shu, Xiu and Li, Zhihui and Liu, Qiao and Chang, Xiaojun and He, Zhenyu and Shi, Guangming.<br />
  "A Comprehensive Review of RGBT Tracking." IEEE TIM (2024).
  [[paper](https://ieeexplore.ieee.org/abstract/document/10616144)] 

:boom:Mengmeng Wang, Teli Ma, Shuo Xin, Xiaojun Hou, Jiazheng Xing, Guang Dai, Jingdong Wang, Yong Liu.<br />
  "Visual Object Tracking across Diverse Data Modalities: A Review." ArXiv (2024).
  [[paper](https://arxiv.org/abs/2412.09991)]

- Zeshi Chen and Caiping Peng and Shuai Liu and Weiping Ding.<br />
  "Visual object tracking: Review and challenges." Applied Soft Computing (2025).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S156849462500451X)] 

- Fereshteh Aghaee Meibodi, Shadi Alijani, Homayoun Najjaran.<br />
  "A Deep Dive into Generic Object Tracking: A Survey." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2507.23251)] 

:boom:Zhangyong Tang, Tianyang Xu, Xuefeng Zhu, Hui Li, Shaochuan Zhao, Tao Zhou, Chunyang Cheng, Xiaojun Wu, Josef Kittler.<br />
  "Omni Survey for Multimodality Analysis in Visual Object Tracking." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2508.13000)] 
  [[project](https://github.com/Zhangyong-Tang/Awesome-MultiModal-Visual-Object-Tracking)]

:boom:Mengmeng Wang, Xiangjie Kong, Guojiang Shen.<br />
  "Visual Object Tracking across Modalities: Foundations, Methods, and Future Directions." e-Book (2026).
  [[book](https://link.springer.com/book/10.1007/978-981-95-3664-1)]
  
## Embodied Visual Tracking
### Datasets
Coming soon.

### Papers
#### 2027
- **UAV-VLA Track:** Qiyao Zhang, Shuhua Zheng, Jianli Sun, Chengxiang Li, Xianke Wu, Deyi Ji, Qi Zhu, Zihan Song, Junqing Yang, Zhiyong Cui, Yisheng Lv, Yonglin Tian.<br />
  "UAV-VLA Track: Benchmarking Vision-Language-Action Models for Embodied Aerial Tracking." AAAI (2027).
  [[paper](https://arxiv.org/abs/2604.02241v3)] 
  [[code](https://huggingface.co/datasets/Flying-Intelligence/UAV-VLA-Track)]

#### 2026
- **EDT-Bench & EDT:** Jingyu Zhang, Dongdong Li, Yangliu Kuai, Yan Fan, Pengfei Zhu.<br />
  "Embodied Drone Tracking in the Wild: Benchmark and Baseline." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2612.31889)]
  
- **UniTWM:** Jianan Zhang, Yitian Chen, Andrew Xu, Hailong Wang, Yanan Zhang, Wei Jia, Erkang Cheng.<br />
  "UniTWM: Unified Target-Centric World Modeling for Embodied Visual Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2612.40159)] 
  [[code](https://zjnhfut.github.io/unitwm/)]
  
- **LatentTrack:** Yuan Tang, Kaiwen Zhang, Chonglin Sun, Haibo Yang.<br />
  "LatentTrack: Structured Latent Reasoning for Embodied Visual Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2612.37273)] 

- **TrackWAM:** Zeying Gong, Heting Ying, Peng Liu, Yangyi Zhong, Rong Li, Tiancheng Zhao, Junwei Liang.<br />
  "TrackWAM: Learning Predictive Dynamics for Embodied Visual Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2611.39292)] 
  [[code](https://zeying-gong.github.io/TrackWAM-Web/)]
  
- **360UAV-ETrack:** Bingyu Li, Wu Du, Zhiyuan Zhao, Junyu Gao, Xuelong Li.<br />
  "Towards 360∘ Embodied UAV Tracking Without Turning." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2611.33934)] 
  [[code](https://libingyu01.github.io/360UAV-ETrack_360UAV-TVLA/)]
  
- **MCWM:** Jiahao Zhang, Xuan Yao, Junyu Gao, Changsheng Xu.<br />
  "Motion Conditioned World Modeling for Embodied Visual Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2611.32900)]
  
- **TRACE:** Mingyang Lyu, Gongce Cao, Yiyang Jia, Lu Jia, Erliang Lin, Yuhao Zhang, Yinqian Sun, Pin Lyu, Feifei Zhao, Bo Wang.<br />
  "TRACE: Target-State Risk-Aligned Conditional Execution for Embodied Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2610.41275)] 

- **VP-EVT:** Yanci Wen, Tianle Zeng, Jianwei Peng, Weixi Situ, Hanjing Ye, Hong Zhang.<br />
  "VP-EVT: Active Visibility Preservation for Embodied Visual Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2610.21999)]
  
- **CST-WM:** Junyi Hu, Shuaihang Yuan, Yi Fang.<br />
  "CST-WM: A Causally Structured World Model for Embodied Visual Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2609.06302)] 
  [[code](https://junyi2005.github.io/cst-wm/)]
  
- **TrAct:** Zhi Cao, Howard Ji, Kevin Zhang, Kuangzhi Ge, Li Fei-Fei, Jiajun Wu, Huang Huang.<br />
  "TrAct: Bridging Robot Control and Visual Prediction with Visual Tracks." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2608.24101)]
  
- **ReferTrack:** Hanjing Ye, Tianle Zeng, Jiazhao Zhang, Shaoan Wang, Zibo Zhang, Weisi Situ, Yuchen Zhou, Yonggen Ling, Hong Zhang.<br />
  "ReferTrack: Referring Then Tracking for Embodied Visual Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2607.20061)] 
  [[code](https://github.com/MedlarTea/referTrack)]
  
- **CosFly-VLA:** Ruilong Ren, Songsheng Cheng, Yunpeng Zhou, Hanxuan Chen, Xiangyue Wang, Tianle Zeng, Shuai Yuan, Binbo Li, Hanzhong Guo, Ji Pei, Da Zhang, Kangli Wang.<br />
  "CosFly-VLA: A Spatially Aware Vision-Language-Action Model for UAV Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2607.15004)]
  
- **USS:** Yuchen Xie, Xinyu Zhou, Kuangji Zuo, Yanshuo Lu, Fengrui Huang, Boyu Ma, Jianfei Yang.<br />
  "USS: Unified Spatial-Semantic Prompts for Embodied Visual Tracking with Latent Dynamics Learning." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2606.25880)] 
  [[code](https://arescheah.github.io/uss-project-page/)]
  
- **HCLT:** Wei, Xile, Jiacheng Li, and Meili Lu.<br />
  "A Hybrid Closed-Loop Tracker Fusing a Kalman Filter State Observer for Fast and Robust Embedded Visual Tracking." Electronics (2026).
  [[paper](https://www.mdpi.com/2079-9292/15/11/2276)]
  
- **DeTrack:** Guyue Hu, Haoming Liu, Siyuan Song, Chenglong Li, Feng Chen, Jin Tang.<br />
  "DeTrack: A Benchmark and Altitude-Aware Dual World Model for Drone-embodied Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2605.17451)]

- **CosFly-Track:** Xiangyue Wang, Hanxuan Chen, Songsheng Cheng, Ruilong Ren, Jie Zheng, Shuai Yuan, Tianle Zeng, Hanzhong Guo, Kangli Wang, Ji Pei.<br />
  "CosFly-Track: A Large-Scale Multi-Modal Dataset for UAV Visual Tracking via Multi-Constraint Trajectory Optimization." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2605.17776)] 
  [[code](https://huggingface.co/AutelRobotics/CosFly-Track)]
  
- **AdaTracker:** Kui Wu, Hao Chen, Jinzhu Han, Haijun Liu, Churan Wang, Yizhou Wang, Zhoujun Li, Si Liu, Fangwei Zhong.<br />
  "AdaTracker: Learning Adaptive In-Context Policy for Cross-Embodiment Active Visual Tracking." IEEE ROBOTICS AND AUTOMATION LETTERS (2026).
  [[paper](https://arxiv.org/abs/2604.20305)]
  
- **UAV-Track VLA:** Qiyao Zhang, Shuhua Zheng, Jianli Sun, Chengxiang Li, Xianke Wu, Zihan Song, Zhiyong Cui, Yisheng Lv, Yonglin Tian.<br />
  "UAV-Track VLA: Embodied Aerial Tracking via Vision-Language-Action Models." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2604.02241)] 
  [[code](https://github.com/Hub-Tian/UAVTrack_VLA)]
  
#### 2025
- **TrackVLA++:** Jiahang Liu, Yunpeng Qi, Jiazhao Zhang, Minghan Li, Shaoan Wang, Kui Wu, Hanjing Ye, Hong Zhang, Zhibo Chen, Fangwei Zhong, Zhizheng Zhang, He Wang.<br />
  "TrackVLA++: Unleashing Reasoning and Memory Capabilities in VLA Models for Embodied Visual Tracking." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2510.07134)] 
  [[code](https://pku-epic.github.io/TrackVLA-plus-plus-Web/)]
  
- **TrackVLA:**  Shaoan Wang, Jiazhao Zhang, Minghan Li, Jiahang Liu, Anqi Li, Kui Wu, Fangwei Zhong, Junzhi Yu, Zhizheng Zhang, He Wang.<br />
  "TrackVLA: Embodied Visual Tracking in the Wild." CoRL (2025).
  [[paper](https://arxiv.org/abs/2505.23189)]
  [[project](https://pku-epic.github.io/TrackVLA-web/)]
  [[code](https://github.com/wsakobe/TrackVLA)]
  
- **HIEVT:** Kui Wu, Hao Chen, Churan Wang, Fakhri Karray, Zhoujun Li, Yizhou Wang, Fangwei Zhong.<br />
  "Hierarchical Instruction-aware Embodied Visual Tracking." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2505.20710)] 
  [[code](https://sites.google.com/view/hievt)]

- **EVT-Recovery-Assistant:** Kui Wu, Shuhang Xu, Hao Chen, Churan Wang, Zhoujun Li, Yizhou Wang, Fangwei Zhong.<br />
  "VLM Can Be a Good Assistant: Enhancing Embodied Visual Tracking with Self-Improving Visual-Language Models." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2505.20718)] 
  [[code](https://sites.google.com/view/evt-recovery-assistant)]
  
#### 2024
- Fangwei Zhong, Kui Wu, Hai Ci, Churan Wang, Hao Chen.<br />
  "Empowering Embodied Visual Tracking with Visual Foundation Models and Offline RL." ECCV (2024).
  [[paper](https://arxiv.org/abs/2404.09857)] 
  [[code](https://sites.google.com/view/offline-evt)]

  
## Vision-Language Tracking
### Datasets
| Dataset | Pub. & Date  | WebSite | Introduction |
|:-----:|:-----:|:-----:|:-----:|
|  [OTB99-L](https://openaccess.thecvf.com/content_cvpr_2017/papers/Li_Tracking_by_Natural_CVPR_2017_paper.pdf)   |  CVPR-2017  |  [OTB99-L](https://github.com/QUVA-Lab/lang-tracker)  |   99 videos  |  
|  [LaSOT](https://arxiv.org/abs/2009.03465)   |   CVPR-2019   |  [LaSOT](https://github.com/HengLan/LaSOT_Evaluation_Toolkit)  | 1400 videos  |  
|  [LaSOT_EXT](https://arxiv.org/pdf/1809.07845.pdf)   |   IJCV-2021   |  [LaSOT_EXT](https://github.com/HengLan/LaSOT_Evaluation_Toolkit)  |  150 videos  |  
|  [TNL2K](https://arxiv.org/pdf/2103.16746.pdf)   |   CVPR-2021  |  [TNL2K](https://github.com/wangxiao5791509/TNL2K_evaluation_toolkit)  |  2000 videos  |  
|  [WebUAV-3M](https://arxiv.org/abs/2201.07425)   |   TPAMI-2023   |  [WebUAV-3M](https://github.com/983632847/WebUAV-3M)  |  4500 videos, 3.3 million frames, UAV tracking, vision-language-audio |  
|  [MGIT](https://huuuuusy.github.io/files/MGIT.pdf)   |   NeurIPS-2023   |  [MGIT](http://videocube.aitestunion.com/)  |  150 long video sequences, 2.03 million frames,  three semantic grains (i.e., action, activity, and story)  |  
|  [VastTrack](https://arxiv.org/abs/2403.03493)   |   NeurIPS-2024   |  [VastTrack](https://github.com/HengLan/VastTrack)  |  50,610 video sequences, 4.2 million frames, 2,115 classes  |  
|  [WebUOT-1M](https://arxiv.org/abs/2405.19818)   |   NeurIPS-2024   |  [WebUOT-1M](https://github.com/983632847/Awesome-Multimodal-Object-Tracking/tree/main/WebUOT-1M)  |  The first million-scale underwater object tracking dataset contains 1,500 video sequences, 1.1 million frames |  
|  [ElysiumTrack-1M](https://arxiv.org/abs/2403.16558)   |   ECCV-2024   |  [ElysiumTrack-1M](https://github.com/Hon-Wong/Elysium)  |   A large-scale dataset that supports three tasks: single object tracking, reference single object tracking, and video reference expression generation, with 1.27 million videos |  
|  [VLT-MI](https://arxiv.org/abs/2409.08887)   |   arXiv-2024   | [VLT-MI](http://videocube.aitestunion.com/) |  A dataset for multi-round, multi-modal interaction, with 3,619 videos. |  
|  [DTVLT](https://arxiv.org/abs/2410.02492)   |   arXiv-2024   | [DTVLT](http://videocube.aitestunion.com/) |  A multi-modal diverse text benchmark for visual language tracking (RGBL Tracking). |  
|  [SemTrack](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/03555.pdf)   |   ECCV-2024   | [SemTrack](https://forms.office.com/Pages/ResponsePage.aspx?id=drd2NJDpck-5UGJImDFiPQJNzw6AhuZDkzEViiWzJltUNjhKM01KWjhXN0FBNjcxNVBZQk03VVFHQi4u) |   A large-scale dataset comprising 6.7 million frames from 6,961 videos, capturing the semantic trajectory of targets across 52 interaction classes and 115 object classes. |
|  [UW-COT220](https://arxiv.org/abs/2409.16902)   |   CVPR Workshop-2025   | [UW-COT220](https://github.com/983632847/Awesome-Multimodal-Object-Tracking/tree/main/UW-COT220) |  The first multimodal underwater camouﬂaged object tracking dataset with 220 videos. |  
|  [VL-SOT500](https://arxiv.org/abs/2504.01321)   |   Information Fusion-2025   | [VL-SOT500](https://github.com/983632847/Awesome-Multimodal-Object-Tracking/tree/main/VL-SOT500) | The first large-scale multi-modal small object tracking dataset with two subsets, VL-SOT230 and VL-SOT270, designed for benchmarking generic and high-speed small object tracking, respectively.  |
|  [TNLLT](https://arxiv.org/abs/2508.05221)   |   arXiv-2025   | [TNLLT](https://github.com/Event-AHU/Open_VLTrack) | A large-scale long-term vision-language tracking benchmark dataset with 200 video sequences. |
|  [UAV-Anti-UAV](https://arxiv.org/abs/2512.07385)   |   arXiv-2025   | [UAV-Anti-UAV](https://github.com/983632847/Awesome-Multimodal-Object-Tracking) | The first million-scale multi-modal UAV-Anti-UAV benchmark, comprising 1.05 million frames across 1,810 videos.  |  
|  [MUOT-3M](https://arxiv.org/abs/2602.18006)   |   arXiv-2026   | [MUOT-3M](https://github.com/AhsanBaidar/MUOT-3M_Dataset) | A 3 million frame multimodal underwater benchmark, comprising 3,030 videos.  |
|  [RMOT26](https://arxiv.org/abs/2603.13759)   |   arXiv-2026   |  [RMOT26](https://huggingface.co/datasets/GAASH-Lab/RMOT26)  |  A diagnostic benchmark for reference-grounded, query-conditioned tracking, built from 7 MOT datasets (DanceTrack, MOT16/17, MOT20, SportsMOT, DAMUNT, PETS). 1,000 test instances (900 single-object, 100 multi-object), with occlusion-aware queries.  |
|  [U3-RGBT](https://arxiv.org/abs/2612.44408)   |   arXiv-2026   | [U3-RGBT](https://github.com/983632847/Awesome-Multimodal-Object-Tracking) | The first unaligned RGBT UAV-Anti-UAV tracking benchmark, comprising 210 paired RGB-TIR video sequences totaling 282 K frames. |  


### Papers
#### 2027
- **MTATrack:** Gao Yike, Jiang Xinrui, Cao Bing.<br />
  "MTATrack: Multimodal Temporal Alignment for Vision-Language Tracking." AAAI (2027).
  [[paper](https://mp.weixin.qq.com/s/B7rj0_9ULDWi6sPLQlMuyg)] 
  [[code](https://github.com/sherlock-gyk/MTATrack)]
  
#### 2026
- **U3-RGBT:** Chunhui Zhang, Zhilong Zhang, Chengwei Li, Xiaoyang Lin, Jiajun Zhu, Dawei Lu, Yong Wang, Hongqi Fan.<br />
  "Unaligned RGBT UAV-Anti-UAV Tracking: A Benchmark." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2612.44408)] 
  [[code](https://github.com/983632847/Awesome-Multimodal-Object-Tracking)]
  
- **TextTrack:** Ahmed Elgazwy, Omar Abdelaziz, Mahmoud Soliman, Mohamed S. Shehata.<br />
  "What Does a Caption Add to a Visual Tracker? A Controlled Study of Generated Language in One-Stream Tracking." WACV Workshops (2026).
  [[paper](https://openaccess.thecvf.com/content/WACV2027W/MAVU/html/Elgazwy_What_Does_a_Caption_Add_to_a_Visual_Tracker_A_WACVW_2027_paper.html)]
  
- **CatchAnything:** Jiawen Wen, Shuo Rong, Tianran Zhang, Shihao Wang, Penglei Sun, Wenxuan Song, Zhuoning Guo, Zhihao Wei, Henghua Zhang, Haoang Li, Xiaowen Chu.<br />
  "CatchAnything: Fast Tracking Meets Sparse Memory-Guided MLLM Grounding for Vision-Language Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2612.09833)] 
  [[code](https://jeffry-wen.github.io/CatchAnything/)]
  
- **SEVLT:** Chuang Yang,Yuqin Zhu,Zhi Wang.<br />
  "Vision-language tracking based on efficient semantic information updating." PLOS One (2026).
  [[paper](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0362753)]
  
- **VQATrack:** Lingling Yang, et al.<br />
  "VQATrack:Visual Question Answering Model-Driven Lightweight UAV Visual-Language Object Tracking." ArXiv (2026).
  [[paper](https://www.researchsquare.com/article/rs-11561893/v1)] 
  [[code](https://github.com/yll1214/VQATrack)]
  
- **RABiT-TDM:** Yufan Wang, et al.<br />
  "Alignment Beyond Language: Risk-Aware Satellite Video Tracking With a Prompt-Conditioned Foundation Model." TDSC (2026).
  [[paper](https://www.computer.org/csdl/journal/tq/5555/01/11806754/2lzBEKbGO4w)]
  
- **TLOT:** Zhang, Guangtong and Mu, Yuhao and Chang, Chunyu and Ma, Hanbin and Bai, Tian.<br />
  "Temporal Language Optimization for Vision-Language Tracking." IEEE Access (2026).
  [[paper](https://doi.org/10.1109/ACCESS.2026.3749597)]
  
- **QTrack:** Tajamul Ashraf, Tavaheed Tariq, Sonia Yadav, Abrar Ul Riyaz, Adab Ismail, Moloud Abdar, Janibul Bashir.<br />
  "QTrack: Learning to Use Temporal Evidence for Reference-Grounded Video Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2603.13759)] 
  [[code](https://github.com/gaash-lab/QTrack)]
  
- **LVTrack:** Han Wang, Yuxuan Liu, Yuhan Sun, Jian Yang, Xiaotong Xu, Yixuan Lv, Zhuang Zhou, Shengyang Li.<br />
  "Efficient Language-to-Vision Feature Injection for Referring Single-Object Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2608.29126)]
  
- **Mg3DVLT-Net:** Hongkai Wei and Rong Wang and Keyu Guo and Yongle Huang and Shijie Sun and Xiangyu Song and Mingtao Feng and Naveed Akhtar.<br />
  "Multi-granularity 3D Visual Language Tracking from monocular videos: A benchmark and model." PR (2026).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S0031320326017358)] 
  [[code](https://anonymous.4open.science/r/Mg3DVLT)]
  
- **BSTrack:** Zhen, Yihao and Wang, Qiang and Qu, Liangqiong and Fan, Huijie.<br />
  "BSTrack: Bridging Cross-Modal Spatio-Temporal Differences in Vision-Language Tracking." TCSVT (2026).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11660711)]
  
- **UTPTrack:** Li Yin and Yi Fan and Yu Sun and Baigang Mi.<br />
  "UTPTrack: Unlocking Text Potential via cascaded alignment and adaptive temporal modeling for Vision–Language Tracking." PR (2026).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S003132032601616X)]
  
- **VL-METrack:** Liqiang Liu and Lingling Yang and Feng Huang and Yanfang Fu and Tiantian Feng and Shu Wang and Anyuan Xie and Zijian Cao.<br />
  "A unified decision-driven framework: Long-term tracking via visual-language models with motion estimation." Neural Networks (2026).
  [[paper](https://www.sciencedirect.com/science/article/pii/S0893608026009640)] 
  [[code](https://github.com/yll1214/VL-METrack)]
  
- **SeDCP:** Ding Ma; Zexu Zhang; Xiangqian Wu.<br />
  "Self-Chained Dynamic Context Perception to Tracking by Natural Language Specification." TIP (2026).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11644814)]
  
- **DynaMix-VLT:** Huanlong Zhang, Linjie Zhou, Liao Zhu, Fengli Shen, Jingjing Wu & Jianwei Zhang.<br />
  "DynaMix-VLT: Dynamic Multi-head Attention and Semantic-guided Modal Mixing for Robust Vision-language Tracking." MIR (2026).
  [[paper](https://link.springer.com/article/10.1007/s11633-025-1605-x)] 

- **DTP-Track:** Xiong, Geng and Zhong, Bineng and Liang, Qihua and Li, Xiaohai and Li, Ning and Song, Shuxiang.<br />
  "DTP-Track: Diversity-Guided Token Pruning and Purification for Vision-Language Tracking." TCSVT (2026).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11622554)]
  
- **SATATrack:** Xiaozhen Qiao, Da Zhang, Yubin Guo, Junyu Gao, Zhiyuan Zhao, Xuelong Li.<br />
  "Semantic-Aware Temporal Adaptation for UAV Anti-UAV Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2607.26511)] 
  [[code](https://github.com/XiaozhenQiao/SATATrack)]
  
- **DFD-CLIP:** Bai, Jing and Fu, Xiwen and Zhu, Guopu and Wu, Ligang and You, Jinkun and Gao, Yang and Kwong, Sam.<br />
  "DFD-CLIP: A Unified Vision-Language Framework for Driving Fatigue Detection with Temporal Modeling and Adaptive Prompt Learning." TMM (2026).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11558523)] 
  [[code](https://github.com/JingBai-bit/DFD-CLIP)]
  
- Xiao Wang, Liye Jin, Dan Xu, Yuehang Li, Lan Chen, Yaowei Wang, Yonghong Tian, Jin Tang.<br />
  "Dynamic Parsing and Updating Natural Language Specification using VLMs for Robust Vision-Language Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2606.29357)] 
  [[code](https://github.com/Event-AHU/Open_VLTrack)]
  
- **CET-Track:** Kang, W., Peng, Y., Li, Q. et al.<br />
  "CET-Track: exploring fine-grained information enhancement for visual-language object tracking." Complex & Intelligent Systems (2026).
  [[paper](https://link.springer.com/article/10.1007/s40747-026-02365-6)]
  
- **4DVLT:** Chaoyue Li, Boxue Yang, Shengyao Zhou, Haoyang Wu, Rui Qian, Linfeng Zhang.<br />
  "4DVLT: Dynamic Scene Understanding with Worldline-Centered Vision-Language Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2606.22631)] 
  [[code](https://github.com/mikubaka88/4DVLT)]
  
- **TFBTrack:** Jiahao Wang, Fang Liu, Licheng Jiao, Hao Wang, Shuo Li, Lingling Li, Puhua Chen, Xu Liu, Xinyan Huang.<br />
  "TFBTrack: Target-Aware Foreground-Background Modeling for vision-language tracking." PR (2026).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S0031320326012380)] 
  
- **CFPTrack:** Zhang, Zhibin and Xue, Wanli and Zhang, Kaihua and Wu, Yangcan and Chen, Shengyong.<br />
  "Cross-Modality Fourier Prompt Tuning for Generalizable Visual-Language Tracking." TMM (2026).
  [[paper](https://ieeexplore.ieee.org/document/11552016/)] 

- **DMPGTrack:** Huanlong Zhang, et al.<br />
  "Dynamic multi-modal prompt generation for Visual-Language Tracking." Signal Processing: Image Communication (2026).
  [[paper](https://www.sciencedirect.com/science/article/pii/S0923596526001062)]
  
- **DAVL-Track:** Wu, C., Lin, M., Wang, Q. et al.<br />
  "Dynamic language adjustment and asymmetric fusion for vision-language tracking." Cluster Comput  (2026).
  [[paper](https://doi.org/10.1007/s10586-026-06019-7)]
  
- **ATA:** Kang, Wenchao, Xuekai Zhang, Yueping Peng, Wei Tang, Qilong Li, Hexiang Hao, Kang Liu, and Qinghe Chen.<br />
  "ATA: A Benchmark for Vision–Language Tracking in Air-to-Air Counter-UAV of Tiny Drones." Drones (2026).
  [[paper](https://www.mdpi.com/2504-446X/10/6/429)] 
  [[code](https://github.com/kkbushi/ATA)]
  
- **MVLM:** Dae-Hyeon Park, Mina Baek, Jeong-Hun Ha, Chan-Seop Park,
Jamshidjon Ganiev, Seung-Hwan Bae.<br />
  "MVLM: Template-Free Tracking via Vision–Language Margin Confidence and Memory-Gated Tracking." CVPR (2026).
  [[paper](https://openaccess.thecvf.com/content/CVPR2026/html/Park_MVLM_Template-Free_Tracking_via_Vision-Language_Margin_Confidence_and_Memory-Gated_Tracking_CVPR_2026_paper.html)] 
  [[project](https://mvlm-tft.github.io/)]
  [[code](https://github.com/inha-vllab/MVLM)]
  
- **TIMI:** Kaiyang Lan ⋅ Ying Cui ⋅ Chenchen Jing ⋅ Jianwei Zheng ⋅ Dongyan Guo.<br />
  "Beyond Explicit Language: Plug-and-Play Visual-to-Linguistic Modeling Toward General Object Tracking." CVPR (2026).
  [[paper](https://cvpr.thecvf.com/virtual/2026/poster/39805)] 
  [[code](XXXXXXXXXXXXXXXXXXXXXX)]
  
- **Diff-Tracking:** Zhengbo Zhang, Zhigang Tu, Junsong Yuan, De Wen Soh, Bo Du.<br />
  "Leveraging Text-to-Image Diffusion Models for Unsupervised Visual Object Tracking." TPAMI (2026).
  [[paper](https://arxiv.org/abs/2605.26933)]
  
- **TVT-Net:** Arne De, VosJules Vercauteren, Callum Hensley, Callum Hensley, Kobe Van Loon.<br />
  "Foundation-Grounded Heatmap Conversion for Robust Vision-Language Tracking." ArXiv (2026).
  [[paper](https://www.researchgate.net/publication/404945916_Foundation-Grounded_Heatmap_Conversion_for_Robust_Vision-Language_Tracking)]
  
- **UOVLT:** Hao Dong, Ziang Li, Peipei Song, Huanlong Zhang, Bin Jiang, Bineng Zhong.<br />
  "Updatable one-stream Vision-Language tracking via multilayer perceptual memory network." PR (2026).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S0031320326007569)]
  
- **SVLTrack:** Yaozong Zheng, Bineng Zhong, Qihua Liang, Shuimu Zeng, Haiying Xia, Shuxiang Song.<br />
  "Learning to Track Instance from Single Nature Language Description." CVPR (2026).
  [[paper](https://arxiv.org/abs/2605.07064)]
  
- **VL-UniTrack:** Boyue Xu, Ruichao Hou, Tongwei Ren, Gangshan Wu.<br />
  "VL-UniTrack: A Unified Framework with Visual-Language Prompts for UAV-Ground Visual Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2605.04574)] 
  [[code](https://github.com/xuboyue1999/VL-UniTrack.git)]
  
- **DIFTrack:** Zhou, Ze and Wu, Chen and YongWu and Li, Chaobo and Xu, Yanwei.<br />
  "DIFTrack: Vision-Language Tracking with Deep Interaction Fusion." ICASSP (2026).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11464901)] 
  [[code](https://github.com/ChenWu6369/DIFTrack)]
  
- **DCVLT:** Guo, Guomao and Geng, Gu and Xiong, Youqiang and Zhu, Huayi and Wei, Pengfei and Chen, Rui and Yuan, Di.<br />
  "Dynamic Language Adaptation and Collaborative Memory Modeling for Vision-Language Tracking." ICASSP (2026).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11462109)]
  
- **IMAT:** Yuqing Huang, Guotian Zeng, Zhenqiao Yuan, Zhenyu He, Xin Li, Yaowei Wang, Ming-Hsuan Yang.<br />
  "Interactive Tracking: A Human-in-the-Loop Paradigm with Memory-Augmented Adaptation." CVPR (2026).
  [[paper](https://arxiv.org/abs/2604.01974)] 
  [[code](https://github.com/NorahGreen/InteractTrack.git)]
  
- **ESMT:** Zhang, J., Wei, Y., Li, Y. et al.<br />
  "ESMT: Context-adaptive vision-language tracking with episodic-semantic memory." Applied Intelligence (2026).
  [[paper](https://link.springer.com/article/10.1007/s10489-026-07218-w)]
  
- **SDTrack:** Tian Bai and Shirui Yang and Yang Wang and Guangtong Zhang.<br />
  "Selective Distillation of Language Tokens for Redundancy Suppression in Vision-Language Tracking." ESWA (2026).
  [[paper](https://www.sciencedirect.com/science/article/pii/S0957417426011681)]
  
- **GVLTrack:** Jian Tao, Sixian Chan, Bai Cong, Xiaoqin Zhang.<br />
  "GVLTrack: Global Vision-Language Tracking with Multi-Stage Modal Fusion." ACM Trans. Multimedia Comput. Commun. Appl. (2026).
  [[paper](https://dl.acm.org/doi/10.1145/3803863)]
  
- **ETS-VLTrack:** Changjun Wu and Mengqi Lin and Qiaohua Wang and Huanlong Zhang and Zhoujingzi Qiu and Xiao Wang.<br />
  "Enhancing target semantic information for vision-language tracking." Journal of Visual Communication and Image Representation (2026).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S1047320326000817)]
  
- **ChatTracker:** Zhang, Yu and Sun, Yiming and Zhang, Mi and Yu, Fan and Chen, Shaoxiang and Li, Yang and Wang, Changbo and Zhu, Jianke and Hoi, Steven C.H.<br />
  "ChatTracker: Enhancing Visual Tracking via LLM-Driven Iterative Description Refinement." TPAMI (2026).
  [[paper](https://ieeexplore.ieee.org/document/11435004)] 
  [[code](https://ymsun2020.github.io/ChatTrackerV2_website/)]
  
- **MUOT-3M:** Ahsan Baidar Bakht, Mohamad Alansari, Muhayy Ud Din, Muzammal Naseer, Sajid Javed, Irfan Hussain, Jiri Matas, Arif Mahmood.<br />
"MUOT-3M: A 3 Million Frame Multimodal Underwater Benchmark and the MUTrack Tracking Method ." ArXiv (2026).
[[paper](https://arxiv.org/abs/2602.18006)]
[[code](https://github.com/AhsanBaidar/MUOT-3M_Dataset)]

- **GLAD:** Xingyu Luo, Yidong Cai, Jie Liu, Jie Tang, Gangshan Wu, Limin Wang.<br />
  "GLAD: Generative Language-Assisted Visual Tracking for Low-Semantic Templates." IJCV (2026).
  [[paper](https://link.springer.com/article/10.1007/s11263-026-02774-7)] 
  [[code](https://github.com/Confetti-lxy/GLAD)]
  
- **MPVLT:** Xie, Jianyu and Li, Xin and Lyu, Bo and Fu, Yan and Zhou, Junlin and Chen, Duanbing.<br />
  "MPVLT: An efficient lightweight multi-modal prompted vision-language tracker for target tracking." ICCBDAI (2026).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11387955)]
  
- **SOIBench:** Yipei Wang, Shiyu Hu, Shukun Jia, Panxi Xu, Hongfei Ma, Yiping Ma, Jing Zhang, Xiaobo Lu, Xin Zhao.<br />
  "SOI is the Root of All Evil: Quantifying and Breaking Similar Object Interference in Single Object Tracking." AAAI (2026).
  [[paper](https://arxiv.org/abs/2508.09524)]
  
- **ADTrack:** Guangtong Zhang; Bineng Zhong; Shirui Yang; YangWang; Tian Bai.<br />
  "Aware Distillation for Robust Vision-Language Tracking Under Linguistic Sparsity." AAAI (2026).
  [[paper](https://ojs.aaai.org/index.php/AAAI/article/view/38237)]
    
#### 2025
- **UAV-Anti-UAV:** Chunhui Zhang, Li Liu, Zhipeng Zhang, Yong Wang, Hao Wen, Xi Zhou, Shiming Ge, Yanfeng Wang.<br />
  "How Far are Modern Trackers from UAV-Anti-UAV? A Million-Scale Benchmark and New Baseline." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2512.07385)] 
  [[code](https://github.com/983632847/Awesome-Multimodal-Object-Tracking)]
  [[中文解读](https://mp.weixin.qq.com/s/NKkAKaRbXE2x25FTvoUFoA)]
  
- **VPTracker:** Jingchao Wang, Kaiwen Zhou, Zhijian Wu, Kunhua Ji, Dingjiang Huang, Yefeng Zheng .<br />
  "VPTracker: Global Vision-Language Tracking via Visual Prompt and MLLM." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2512.22799)] 
  [[code](https://github.com/jcwang0602/VPTracker)]
  
- **SAVLT:** Zhao, Jie and Chen, Xin and Li, Shengming and Bo, Chunjuan and Wang, Dong and Lu, Huchuan.<br />
  "Self-Adaptive Vision-Language Tracking With Context Prompting." TIP (2025).
  [[paper](https://ieeexplore.ieee.org/document/11284903)] 
  [[code](https://github.com/zj5559/SAVLT)]

- Borsuk, Vasyl, Vitaliy Yakovyna, and Nataliya Shakhovska.<br />
  "Lightweight Multimodal Adapter for Visual Object Tracking." Big Data and Cognitive Computing (2025).
  [[paper](https://www.mdpi.com/2504-2289/9/11/292)]
  
- **UITrack:** Wang, Jingchao and Wu, Zhijian and Zhang, Wenlong and Liu, Wenhui and Zhang, Jianwei and Huang, Dingjiang.<br />
  "Overcoming Feature Contamination by Unidirectional Information Modeling for Vision-Language Tracking." ICME (2025).
  [[paper](https://ieeexplore.ieee.org/document/11209477)] 
  [[code](https://github.com/jcwang0602/UITrack)]
  
- **CMTrack:** Tang, Yuyang and Ma, Yinchao and Yang, Dengqing and Xiao, Jie and Zhang, Tianzhu.<br />
  "State Space Models for Natural Language Tracking: Exploring Context-adaptive Language Cues." TCSVT (2025).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11207713)]

- **MACT:** Guo, Guomao and Geng, Gu and Tang, Jianing and Liu, Qiao and Yuan, Di.<br />
  "Multi-Scale Adaptive Cascaded Tracking for Vision-Language Integration." SPL (2025).
  [[paper](https://ieeexplore.ieee.org/document/11214228)]

- Shuo Hu and Tongtong Liu and Liyang Han and Run Xing.<br />
  "Vision-language tracking with attention-based optimization." Journal of Visual Communication and Image Representation (2025).
  [[paper](https://www.sciencedirect.com/science/article/pii/S1047320325002585)]
    
- **MDCT:** Zhongjian Huang, Lingling Li, Licheng Jiao, Jinyue Zhang, Long Sun, Xu Liu, Yuting Yang, Jiaxuan Zhao, Wenping Ma, Xiangrong Zhang.<br />
  "Multi-granularity Dynamic Conditional Transformer for Vision-Language Tracking." RoboSoft (2025).
  [[paper](https://dl.acm.org/doi/10.1145/3746267.3762172)] 
  
- **THM:** Xu, Wei, Gu Geng, Xinming Zhang, and Di Yuan.<br />
  "Cross-Modal Alignment Enhancement for Vision–Language Tracking via Textual Heatmap Mapping." AI (2025).
  [[paper](https://doi.org/10.3390/ai6100263)]
  
- **LGTrack:** Jianbo Song, Hong Zhang, Yachun Feng, Hanyang Liu, Yifan Yang.<br />
  "Language-guided Visual Tracking: Comprehensive and Effective Multimodal Information Fusion." ACM Trans. Multimedia Comput. Commun. Appl. (2025).
  [[paper](https://dl.acm.org/doi/10.1145/3757322)]
  
- **ReasoningTrack:** Xiao Wang, Liye Jin, Xufeng Lou, Shiao Wang, Lan Chen, Bo Jiang, Zhipeng Zhang.<br />
  "ReasoningTrack: Chain-of-Thought Reasoning for Long-term Vision-Language Tracking." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2508.05221)] 
  [[code](https://github.com/Event-AHU/Open_VLTrack)]
  
- **ATCTrack:** X. Feng, S. Hu, X. Li, D. Zhang, M. Wu, J. Zhang, X. Chen, K. Huang.<br />
  "ATCTrack: Aligning Target-Context Cues with Dynamic Target States for Robust Vision-Language Tracking." ICCV (2025).
  [[paper](https://arxiv.org/abs/2507.19875)] 
  [[code](https://github.com/XiaokunFeng/ATCTrack)]
  
- **ATSTrack:** Yihao Zhen, Qiang Wang, Yu Qiao, Liangqiong Qu, Huijie Fan.<br />
  "ATSTrack: Enhancing Visual-Language Tracking by Aligning Temporal and Spatial Scales." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2507.00454)]
  
- **R1-Track:** Biao Wang, Wenwen Li.<br />
  "R1-Track: Direct Application of MLLMs to Visual Object Tracking via Reinforcement Learning." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2506.21980)] 
  [[code](https://github.com/Wangbiao2/R1-Track)]
  
- **VLDF:** Zhang, J., Yan, X., Zhang, H. et al.<br />
  "Vision-language discriminative fusion network for object tracking." The Journal of Supercomputing (2025).
  [[paper](https://link.springer.com/article/10.1007/s11227-025-07472-8)]
  
- **Mono3DVLT:** Hongkai Wei · YANG YANG · Shijie Sun · Mingtao Feng · Xiangyu Song · Qi Lei · Hongli Hu · Rong Wang · Huansheng Song · Naveed Akhtar · Ajmal Mian.<br />
  "Mono3DVLT: Monocular-Video-Based 3D Visual Language Tracking." CVPR (2025).
  [[paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Wei_Mono3DVLT_Monocular-Video-Based_3D_Visual_Language_Tracking_CVPR_2025_paper.pdf)] 
  [[code](https://github.com/hongkai-wei/Mono3DVLT)]
  
- **JTD-UAV:** Yifan Wang, Jian Zhao, Zhaoxin Fan, Xin Zhang, Xuecheng Wu, Yudian Zhang, Lei Jin, Xinyue Li, Gang Wang, Mengxi Jia, Ping Hu, Zheng Zhu, Xuelong Li.<br />
  "JTD-UAV: MLLM-Enhanced Joint Tracking and Description Framework for Anti-UAV Systems." CVPR (2025).
  [[paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Wang_JTD-UAV_MLLM-Enhanced_Joint_Tracking_and_Description_Framework_for_Anti-UAV_Systems_CVPR_2025_paper.pdf)]
  
- **CLDTracker:** Mohamad Alansari, Sajid Javed, Iyyakutti Iyappan Ganapathi, Sara Alansari, Muzammal Naseer.<br />
  "CLDTracker: A Comprehensive Language Description for Visual Tracking." Information Fusion (2025).
  [[paper](https://arxiv.org/abs/2505.23704)] 
  [[code](https://github.com/HamadYA/CLDTracker)]
  
- **TMTR:** Guocai Du and Peiyong Zhou and Nurbiya Yadikar and Alimjan Aysa and Kurban Ubul.<br />
  "Toward a dynamic tree-Mamba encoder for UAV tracking with vision-language." KBS (2025).
  [[paper](https://www.sciencedirect.com/science/article/pii/S0950705125007774)]
  
- **MHITrack:** Lei, Lei and Li, Xianxian.<br />
  "Multi-modal Hybrid Interaction Vision-language Tracking." TMM (2025).
  [[paper](https://ieeexplore.ieee.org/abstract/document/10980446)]
  
- **TCMLTrack:** Du, G., Zhou, P., Yadikar, N. et al.<br />
  "Toward based on concentrated multi-scale linear attention real-time UAV tracking using joint natural language specification." Scientific Reports (2025).
  [[paper](https://www.nature.com/articles/s41598-025-85335-1)]
  
- **SATrack:** Tang, Yuyang and Ma, Yinchao and Zhang, Tianzhu.<br />
  "Semantic-aware Network for Natural Language Tracking." TCSVT (2025).
  [[paper](https://ieeexplore.ieee.org/abstract/document/10973162)]
  
- **A-CLIP:** Hong Zhu and Qingyang Lu and Lei Xue and Guanglin Yuan and Kaihua Zhang.<br />
  "Joint feature extraction and alignment in object tracking with vision-language model." Engineering Applications of Artificial Intelligence (2025).
[[paper](https://www.sciencedirect.com/science/article/abs/pii/S0952197625007870)]

- **MAVLT:** Liangtao Shi, Bineng Zhong, Qihua Liang, Xiantao Hu, Zhiyi Mo, Shuxiang Song.<br />
  "Mamba Adapter: Efficient Multi-Modal Fusion for Vision-Language Tracking." TCSVT (2025).
  [[paper](https://ieeexplore.ieee.org/abstract/document/10948517)] 
  [[code](https://github.com/GXNU-ZhongLab/MAVLT)]
  
- **SAKTrack:** Mao, Kaige and Hong, Xiaopeng and Fan, Xiaopeng and Zuo, Wangmeng.<br />
  "A Swiss Army Knife for Tracking by Natural Language Specification." TIP (2025).
  [[paper](https://ieeexplore.ieee.org/document/10947290)] 
  [[code](https://github.com/mkg1204/SAKTrack)]
  
- **ProVLT:** Zong, Chengao and Zhao, Jie and Chen, Xin and Lu, Huchuan and Wang, Dong.<br />
  "Learning Language Prompt for Vision-Language Tracking." TCSVT (2025).
  [[paper](https://ieeexplore.ieee.org/abstract/document/10947500)]
  
- **COST:** Chunhui Zhang, Li Liu, Jialin Gao, Xin Sun, Hao Wen, Xi Zhou, Shiming Ge, Yanfeng Wang.<br />
  "COST: Contrastive One-Stage Transformer for Vision-Language Small Object Tracking." Information Fusion (2025).
  [[paper](https://arxiv.org/abs/2504.01321)]
  [[ResearchGate](https://www.researchgate.net/publication/390421740_COST_Contrastive_One-Stage_Transformer_for_Vision-Language_Small_Object_Tracking)]
  [[code](https://github.com/983632847/Awesome-Multimodal-Object-Tracking/tree/main/VL-SOT500)]
  
- **AITtrack:** Basit Alawode, Sajid Javed.<br />
"AITtrack: Attention-based Image-Text Alignment for Visual Tracking." IEEE Access (2025).
[[paper](https://ieeexplore.ieee.org/document/10944804)]
[[code](https://github.com/BasitAlawode/AITrack)]

- **TrackingMeetsLMM:** Ayesha Ishaq, Jean Lahoud, Fahad Shahbaz Khan, Salman Khan, Hisham Cholakkal, Rao Muhammad Anwer.<br />
  "Tracking Meets Large Multimodal Models for Driving Scenario Understanding." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2503.14498)] 
  [[code](https://github.com/mbzuai-oryx/TrackingMeetsLMM)]

- **AVLTrack:** Xue, Yuanliang and Zhong, Bineng and Jin, Guodong and Shen, Tao and Tan, Lining and Li, Ning and Zheng, Yaozong.<br />
  "AVLTrack: Dynamic Sparse Learning for Aerial Vision-Language Tracking." TCSVT (2025).
  [[paper](https://ieeexplore.ieee.org/document/10922151)] 
  [[code](https://github.com/xyl-507/AVLTrack)]

- **MambaVLT:** Xinqi Liu, Li Zhou, Zikun Zhou, Jianqiu Chen, Zhenyu He.<br />
  "MambaVLT: Time-Evolving Multimodal State Space Model for Vision-Language Tracking." CVPR (2025).
  [[paper](https://arxiv.org/abs/2411.15459)]
  
- **DUTrack:** Xiaohai Li, Bineng Zhong, Qihua Liang, Zhiyi Mo, Jian Nong, Shuxiang Song.<br />
  "Dynamic Updates for Language Adaptation in Visual-Language Tracking." CVPR (2025).
  [[paper](https://arxiv.org/abs/2503.06621)] 
  [[code](https://github.com/GXNU-ZhongLab/DUTrack)]

- **SIEVL-Track:** Li, Ning and Zhong, Bineng and Liang, Qihua and Mo, Zhiyi and Nong, Jian and Song, Shuxiang.<br />
  "SIEVL-Track: Exploring Semantic Information Enhancement for Visual-Language Object Tracking." TCSVT (2025).
  [[paper](https://ieeexplore.ieee.org/abstract/document/10845881)] 

- **UW-COT220 & VL-SAM2:** Chunhui Zhang, Li Liu, Guanjie Huang, Zhipeng Zhang, Hao Wen, Xi Zhou, Shiming Ge, Yanfeng Wang.<br />
  "Underwater Camouflaged Object Tracking Meets Vision-Language SAM2." CVPR Workshop (2025).
  [[paper](https://arxiv.org/abs/2409.16902)]
  [[ResearchGate](https://www.researchgate.net/publication/390421004_Underwater_Camouflaged_Object_Tracking_Meets_Vision-Language_SAM2)]
  [[知乎](https://zhuanlan.zhihu.com/p/19568835256)]
  [[project](https://github.com/983632847/Awesome-Multimodal-Object-Tracking/tree/main/UW-COT220)]

- **MambaTrack:** Chunhui Zhang, Li Liu, Hao Wen, Xi Zhou, Yanfeng Wang.<br />
  "MambaTrack: Exploiting Dual-Enhancement for Night UAV Tracking." ICASSP (2025).
  [[paper](https://arxiv.org/abs/2411.15761)]
  [[code](https://github.com/983632847/Awesome-Multimodal-Object-Tracking/tree/main/Nighttime_UAV_Tracking)]
  
- **CTVLT:** X. Feng, D. Zhang, S. Hu, X. Li, M. Wu, J. Zhang, X. Chen, K. Huang.<br />
  "Enhancing Vision-Language Tracking by Effectively Converting Textual Cues into Visual Cues." ICASSP  (2025).
  [[paper](https://arxiv.org/abs/2412.19648)] 
  [[code](https://github.com/XiaokunFeng/CTVLT)]
  
#### 2024
- **JLPT:** Weng, ZhiMin and Zhang, JinPu and Wang, YueHuan.<br />
  "Joint Language Prompt and Object Tracking." ICME (2024).
  [[paper](https://ieeexplore.ieee.org/document/10687451)] 

- **CPIPTrack:** Zhu, Hong and Lu, Qingyang and Xue, Lei and Zhang, Pingping and Yuan, Guanglin.<br />
  "Vision-Language Tracking With CLIP and Interactive Prompt Learning." TITS (2024).
  [[paper](https://ieeexplore.ieee.org/document/10817474)] 

- **DMITrack:** Zhiyi Mo, Guangtong Zhang, Jian Nong, Bineng Zhong, Zhi Li.<br />
  "Dual-stream Multi-modal Interactive Vision-language Tracking." MMAsia (2024).
[[paper](https://dl.acm.org/doi/10.1145/3696409.3700220)] 

- **PJVLT:** Liang, Yanjie and Wu, Qiangqiang and Cheng, Lin and Xia, Changqun and Li, Jia.<br />
  "Progressive Semantic-Visual Alignment and Refinement for Vision-Language Tracking." TCSVT (2024).
  [[paper](https://ieeexplore.ieee.org/abstract/document/10807368)] 

- **MugTracker:** Zhu, Hong and Zhang, Pingping and Xue, Lei and Yuan, Guanglin.<br />
  "Multi-modal Understanding and Generation for Object Tracking." TCSVT (2024).
  [[paper](https://ieeexplore.ieee.org/document/10777574)] 

- **CogVLM-Track:** Xuexin Liu, Zhuojun Zou & Jie Hao.<br />
  "Adaptive Text Feature Updating for Visual-Language Tracking." ICPR (2024).
  [[paper](https://link.springer.com/chapter/10.1007/978-3-031-78110-0_24)] 

- **VLTVerse:** Xuchen Li, Shiyu Hu, Xiaokun Feng, Dailing Zhang, Meiqi Wu, Jing Zhang, Kaiqi Huang.<br />
  "How Texts Help? A Fine-grained Evaluation to Reveal the Role of Language in Vision-Language Tracking." ArXiv (2024).
  [[paper](https://arxiv.org/abs/2411.15600)] 
  [[project](http://metaverse.aitestunion.com/)]
  
- Li, Hengyou and Liu, Xinyan and Li, Guorong and Wang, Shuhui and Qing, Laiyun and Huang, Qingming.<br />
  "Boost Tracking by Natural Language With Prompt-Guided Grounding." TITS (2024).
  [[paper](https://ieeexplore.ieee.org/abstract/document/10756281)] 

- **ChatTracker:** Yiming Sun, Fan Yu, Shaoxiang Chen, Yu Zhang, Junwei Huang, Chenhui Li, Yang Li, Changbo Wang.<br />
  "ChatTracker: Enhancing Visual Tracking Performance via Chatting with Multimodal Large Language Model." NeurIPS (2024).
  [[paper](https://arxiv.org/abs/2411.01756)] 

- **SemTrack:** Wang, Pengfei and Hui, Xiaofei and Wu, Jing and Yang, Zile and Ong, Kian Eng and Zhao, Xinge and Lu, Beijia and Huang, Dezhao and Ling, Evan and Chen, Weiling and Ma, Keng Teck and Hur, Minhoe and Liu, Jun.<br />
  "SemTrack: A Large-scale Dataset for Semantic Tracking in the Wild." ECCV (2024).
  [[paper](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/03555.pdf)] 
  [[project](https://sutdcv.github.io/SemTrack/)]

- **MemVLT**: Xiaokun Feng, Xuchen Li, Shiyu Hu, Dailing Zhang, Meiqi Wu, Jing Zhang, Xiaotang Chen, Kaiqi Huang.<br />
  "MemVLT: Visual-Language Tracking with Adaptive Memory-based Prompts." NeurIPS (2024).
  [[paper](https://openreview.net/pdf?id=ZK1CZXKgG5)] 
  [[code](https://github.com/XiaokunFeng/MemVLT)]
  
- **DTVLT:** Xuchen Li, Shiyu Hu, Xiaokun Feng, Dailing Zhang, Meiqi Wu, Jing Zhang, Kaiqi Huang.<br />
  "DTVLT: A Multi-modal Diverse Text Benchmark for Visual Language Tracking Based on LLM." ArXiv (2024).
  [[paper](https://arxiv.org/abs/2410.02492)] 
  [[project](http://videocube.aitestunion.com/)]

- **WebUOT-1M:** Chunhui Zhang, Li Liu, Guanjie Huang, Hao Wen, Xi Zhou, Yanfeng Wang.<br />
  "WebUOT-1M: Advancing Deep Underwater Object Tracking with A Million-Scale Benchmark." NeurIPS (2024).
  [[paper](https://arxiv.org/abs/2405.19818)] 
  [[project](https://github.com/983632847/Awesome-Multimodal-Object-Tracking/tree/main/WebUOT-1M)]

- **VLT-MI:** Xuchen Li, Shiyu Hu, Xiaokun Feng, Dailing Zhang, Meiqi Wu, Jing Zhang, Kaiqi Huang.<br />
  "Visual Language Tracking with Multi-modal Interaction: A Robust Benchmark." ArXiv (2024).
  [[paper](https://arxiv.org/abs/2409.08887)]
  [[project](http://videocube.aitestunion.com/)]

- **VastTrack:** Liang Peng, Junyuan Gao, Xinran Liu, Weihong Li, Shaohua Dong, Zhipeng Zhang, Heng Fan, Libo Zhang.<br />
  "VastTrack: Vast Category Visual Object Tracking." NeurIPS (2024).
  [[paper](https://arxiv.org/abs/2403.03493)] 
  [[project](https://github.com/HengLan/VastTrack)]

- **DMTrack:** Guangtong Zhang, Bineng Zhong, Qihua Liang, Zhiyi Mo, Shuxiang Song.<br />
  "Diffusion Mask-Driven Visual-language Tracking." IJCAI (2024).
  [[paper](https://www.ijcai.org/proceedings/2024/0183.pdf)] 

- **ATTracker:** Jiawei Ge, Jiuxin Cao, Xuelin Zhu, Xinyu Zhang, Chang Liu, Kun Wang, Bo Liu.<br />
  "Consistencies are All You Need for Semi-supervised Vision-Language Tracking." ACM MM (2024).
  [[paper](https://openreview.net/pdf?id=jLJ3htNxVX)] 

- **ALTracker:** Zikai Song, Ying Tang, Run Luo, Lintao Ma, Junqing Yu, Yi-Ping Phoebe Chen, Wei Yang.<br />
  "Autogenic Language Embedding for Coherent Point Tracking." ACM MM (2024).
  [[paper](https://arxiv.org/abs/2407.20730)] 
  [[code](https://github.com/SkyeSong38/ALTrack)]

- **ElysiumTrack-1M & Elysium:** Han Wang, Yanjie Wang, Yongjie Ye, Yuxiang Nie, Can Huang.<br />
  "Elysium: Exploring Object-level Perception in Videos via MLLM." ECCV (2024).
  [[paper](https://arxiv.org/abs/2403.16558)] 
  [[code](https://github.com/Hon-Wong/Elysium)]

- **Tapall.ai:** Mingqi Gao, Jingnan Luo, Jinyu Yang, Jungong Han, Feng Zheng.<br />
  "1st Place Solution for MeViS Track in CVPR 2024 PVUW Workshop: Motion Expression guided Video Segmentation." ArXiv (2024).
  [[paper](https://arxiv.org/abs/2406.07043)] 
  [[code](https://github.com/Tapall-AI/MeViS_Track_Solution_2024)]

- **DTLLM-VLT:** Xuchen Li, Xiaokun Feng, Shiyu Hu, Meiqi Wu, Dailing Zhang, Jing Zhang, Kaiqi Huang.<br />
  "DTLLM-VLT: Diverse Text Generation for Visual Language Tracking Based on LLM." CVPRW (2024).
  [[paper](https://arxiv.org/abs/2405.12139)]
  [[project](http://videocube.aitestunion.com/)]

- **UVLTrack:** Yinchao Ma, Yuyang Tang, Wenfei Yang, Tianzhu Zhang, Jinpeng Zhang, Mengxue Kang.<br />
  "Unifying Visual and Vision-Language Tracking via Contrastive Learning." AAAI (2024).
  [[paper](https://arxiv.org/abs/2401.11228)] 
  [[code](https://github.com/OpenSpaceAI/UVLTrack)]

- **QueryNLT:** Yanyan Shao, Shuting He, Qi Ye, Yuchao Feng, Wenhan Luo, Jiming Chen.<br />
  "Context-Aware Integration of Language and Visual References for Natural Language Tracking." CVPR (2024).
  [[paper](https://arxiv.org/abs/2403.19975)] 
  [[code](https://github.com/twotwo2/QueryNLT)]

- **OSDT:** Guangtong Zhang, Bineng Zhong, Qihua Liang, Zhiyi Mo, Ning Li, Shuxiang Song.<br />
  "One-Stream Stepwise Decreasing for Vision-Language Tracking." TCSVT (2024).
  [[paper](https://ieeexplore.ieee.org/abstract/document/10510485)] 

- **TTCTrack:** Zhongjie Mao; Yucheng Wang; Xi Chen; Jia Yan.<br />
  "Textual Tokens Classification for Multi-Modal Alignment in Vision-Language Tracking." ICASSP (2024).
  [[paper](https://ieeexplore.ieee.org/document/10446122)] 

- **MMTrack:** Zheng, Yaozong and Zhong, Bineng and Liang, Qihua and Li, Guorong and Ji, Rongrong and Li, Xianxian.<br />
  "Toward Unified Token Learning for Vision-Language Tracking." TCSVT (2024).
  [[paper](https://ieeexplore.ieee.org/abstract/document/10208210)]
  [[code](https://github.com/Azong-HQU/MMTrack)]

- Ping Ye, Gang Xiao, Jun Liu .<br />
  "Multimodal Features Alignment for Vision–Language Object Tracking." Remote Sensing (2024).
  [[paper](https://www.mdpi.com/2072-4292/16/7/1168)] 

- **VLT_OST:** Mingzhe Guo, Zhipeng Zhang, Liping Jing, Haibin Ling, Heng Fan.<br />
  "Divert More Attention to Vision-Language Object Tracking." TPAMI (2024).
  [[paper](https://ieeexplore.ieee.org/abstract/document/10547435)] 
  [[code](https://github.com/JudasDie/SOTS)]

- **SATracker:** Jiawei Ge, Xiangmei Chen, Jiuxin Cao, Xuelin Zhu, Weijia Liu, Bo Liu.<br />
  "Beyond Visual Cues: Synchronously Exploring Target-Centric Semantics for Vision-Language Tracking." ArXiv (2024).
  [[paper](https://arxiv.org/pdf/2311.17085.pdf)]

- **VLFSE:** Fuchao Yang, Mingkai Jiang, Qiaohong Hao, Xiaolei Zhao, Qinghe Feng.<br />
  "VLFSE: Enhancing visual tracking through visual language fusion and state update evaluator." Machine Learning with Applications (2024).
  [[paper](https://www.sciencedirect.com/science/article/pii/S2666827024000641)] 

  
#### 2023
- **WebUAV-3M:** Chunhui Zhang, Guanjie Huang, Li Liu, Shan Huang, Yinan Yang, Xiang Wan, Shiming Ge, Dacheng Tao.<br />
  "WebUAV-3M: A Benchmark for Unveiling the Power of Million-Scale Deep UAV Tracking." TPAMI (2023).
  [[paper](https://arxiv.org/abs/2201.07425)] 
  [[project](https://github.com/983632847/WebUAV-3M)]
  
- **All in One:** Chunhui Zhang, Xin Sun, Li Liu, Yiqian Yang, Qiong Liu, Xi Zhou, Yanfeng Wang.<br />
  "All in One: Exploring Unified Vision-Language Tracking with Multi-Modal Alignment." ACM MM (2023).
  [[paper](https://arxiv.org/abs/2307.03373)] 
  [[code](https://github.com/983632847/All-in-One)]

- **CiteTracker:** Xin Li, Yuqing Huang, Zhenyu He, Yaowei Wang, Huchuan Lu, Ming-Hsuan Yang.<br />
  "CiteTracker: Correlating Image and Text for Visual Tracking." ICCV (2023).
  [[paper](https://arxiv.org/abs/2308.11322)] 
  [[code]( https://github.com/NorahGreen/CiteTracker)]

- **JointNLT:** Li Zhou, Zikun Zhou, Kaige Mao, Zhenyu He.<br />
  "Joint Visual Grounding and Tracking with Natural Language Specifcation." CVPR (2023).
  [[paper](https://arxiv.org/abs/2303.12027#:~:text=Tracking%20by%20natural%20language%20specification%20aims%20to%20locate,tracking%20model%20to%20implement%20these%20two%20steps%2C%20respectively.)] 
  [[code](https://github.com/lizhou-cs/JointNLT)]

- **MGIT:** Shiyu Hu, Dailin Zhang, Meiqi Wu, Xiaokun Feng, Xuchen Li, Xin Zhao, Kaiqi Huang.<br />
  "A Multi-modal Global Instance Tracking Benchmark (MGIT): Better Locating Target in Complex Spatio-temporal and Causal Relationship." NeurIPS (2023).
  [[paper](https://papers.nips.cc/paper_files/paper/2023/file/4ea14e6090343523ddcd5d3ca449695f-Paper-Datasets_and_Benchmarks.pdf)] 
  [[code](http://videocube.aitestunion.com/)]

- **DecoupleTNL:** Ma, Ding and Wu, Xiangqian.<br />
  "Tracking by Natural Language Specification with Long Short-term Context Decoupling." ICCV (2023).
  [[paper](https://ieeexplore.ieee.org/document/10378598/references#references)] 

- Haojie Zhao, Xiao Wang, Dong Wang, Huchuan Lu, Xiang Ruan.<br />
  "Transformer vision-language tracking via proxy token guided
  cross-modal fusion." PRL (2023).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S0167865523000545)] 

- **OVLM:** Zhang, Huanlong and Wang, Jingchao and Zhang, Jianwei and Zhang, Tianzhu and Zhong, Bineng.<br />
  "One-Stream Vision-Language Memory Network for Object Tracking." TMM (2023).
  [[paper](https://ieeexplore.ieee.org/document/10149530)]
  [[code](https://github.com/wjc0602/OVLM)]
  
- **VLATrack:** Zuo, Jixiang and Wu, Tao and Shi, Meiping and Liu, Xueyan and Zhao, Xijun.<br />
  "Multi-Modal Object Tracking with Vision-Language Adaptive Fusion and Alignment." RICAI (2023).
  [[paper](https://ieeexplore.ieee.org/document/10489325)] 

#### 2022

- **VLT_TT:** Mingzhe Guo, Zhipeng Zhang, Heng Fan, Liping Jing.<br />
  "Divert More Attention to Vision-Language Tracking." NeurIPS (2022).
  [[paper](https://arxiv.org/abs/2207.01076)] 
  [[code](https://github.com/JudasDie/SOTS)]


- **AdaRS:** Li, Yihao and Yu, Jun and Cai, Zhongpeng and Pan, Yuwen.<br />
  "Cross-modal Target Retrieval for Tracking by Natural Language." CVPR Workshops (2022).
  [[paper](https://ieeexplore.ieee.org/document/9857151)] 

#### 2021
- **TNL2K:** Wang, Xiao and Shu, Xiujun and Zhang, Zhipeng and Jiang, Bo and Wang, Yaowei and Tian, Yonghong and Wu, Feng.<br />
  "Towards More Flexible and Accurate Object Tracking with Natural Language: Algorithms and Benchmark." CVPR (2021).
  [[paper](https://arxiv.org/abs/1809.07845)] 
  [[project](https://sites.google.com/view/langtrackbenchmark/)]

- **LaSOT_EXT:** Heng Fan, Hexin Bai, Liting Lin, Fan Yang, Peng Chu, Ge Deng, Sijia Yu, Harshit, Mingzhen Huang, Juehuan Liu, Yong Xu, Chunyuan Liao, Lin Yuan, Haibin Ling.<br />
  "LaSOT: A High-quality Large-scale Single Object Tracking Benchmark." IJCV (2021).
  [[paper](https://arxiv.org/abs/2009.03465)] 
  [[project](https://github.com/HengLan/LaSOT_Evaluation_Toolkit)]

- **SNLT:** Qi Feng, Vitaly Ablavsky, Qinxun Bai, Stan Sclaroff.<br />
  "Siamese Natural Language Tracker: Tracking by Natural Language Descriptions with Siamese Trackers." CVPR  (2021).
  [[paper](https://arxiv.org/abs/1912.02048)] 
  [[code](https://github.com/fredfung007/snlt)]
  
#### 2019
- **LaSOT:** Heng Fan, Liting Lin, Fan Yang, Peng Chu, Ge Deng, Sijia Yu, Hexin Bai, Yong Xu, Chunyuan Liao, Haibin Ling.<br />
  "LaSOT: A High-quality Benchmark for Large-scale Single Object Tracking." CVPR (2021).
  [[paper](https://arxiv.org/abs/1809.07845)] 
  [[project](http://vision.cs.stonybrook.edu/~lasot/)]

#### 2017
- **OTB99-L:** Zhenyang Li, Ran Tao, Efstratios Gavves, Cees G. M. Snoek, Arnold W.M. Smeulders.<br />
  "Tracking by Natural Language Specification." CVPR (2017).
  [[paper](https://openaccess.thecvf.com/content_cvpr_2017/papers/Li_Tracking_by_Natural_CVPR_2017_paper.pdf)] 
  [[project](https://github.com/QUVA-Lab/lang-tracker)]



## RGBE Tracking
### Datasets
| Dataset | Pub. & Date  | WebSite | Introduction |
|:-----:|:-----:|:-----:|:-----:|
|  [FE108](https://arxiv.org/abs/2109.09052)   |  ICCV-2021   |  [FE108](https://zhangjiqing.com/dataset/)  |  108 event videos  |  
|  [COESOT](https://arxiv.org/abs/2211.11010)   |   PR-2025   |  [COESOT](https://github.com/Event-AHU/COESOT)  |  1354 RGB-event video pairs  |  
|  [VisEvent](https://arxiv.org/abs/2108.05015)   |   TC-2023   |  [VisEvent](https://github.com/wangxiao5791509/VisEvent_SOT_Benchmark)  |  820 RGB-event video pairs |  
|  [EventVOT](https://arxiv.org/abs/2309.14611)   |   CVPR-2024   |  [EventVOT](https://github.com/Event-AHU/EventVOT_Benchmark)  |  1141 event videos  |  
|  [FELT](https://arxiv.org/pdf/2403.05839v1)   |   arXiv-2024   |  [FELT](https://github.com/Event-AHU/FELT_SOT_Benchmark)  |  742 RGB-event video pairs  |  
|  [MEVDT](https://arxiv.org/abs/2407.20446)   |   arXiv-2024   |  [MEVDT](https://doi.org/10.7302/d5k3-9150)  |  63 multimodal sequences with 13k images, 5M events, 10k object labels and 85 trajectories  |  
|  [FELT v2](https://arxiv.org/pdf/2403.05839.pdf)   |   arXiv-2025   |  [FELT v2](https://github.com/Event-AHU/FELT_SOT_Benchmark)  |  1,044 long-term RGB-event video pairs  |  
|  [CRSOT](https://arxiv.org/abs/2401.02826)   |   TMM-2025   |  [CRSOT](https://github.com/Event-AHU/Cross_Resolution_SOT)  |   1030 RGB-event video pairs |  
|  [VETD220](https://ieeexplore.ieee.org/document/11458000)   |   TCSVT-2026   |  [VETD220](https://github.com/QiuuuJY/VETD220)  |   220 videos and 68,379 visible-event sequence pairs for tracking drones |  


### Papers
#### 2026
- **EPF:** Fuling Lin, Junjie Ye, Zhiqiang Chen, Changhong Fu, Peng Lu.<br />
  "Learning Event Perturbation Field for Continuous Event Stream-Based Object Tracking." IEEE Robotics and Automation Letters (2026).
  [[paper](https://arxiv.org/abs/2612.22313)] 
  [[code](https://epft.github.io/)]
  
- **TrackAnyMotion:** Roberto Pellerito, Zijia Dai, Laurent Kneip, Davide Scaramuzza.<br />
  "3D Tracking Any Point with Events and Frames." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2611.32883)]
  
- **MambaTrack:** Muyu Li and Jinlin You and Mingxin Liu and Shengming Li and Xudong Zhao.<br />
  "Adaptive Multimodal Fusion of RGB and Event Streams via Gated State Transitions for Object Tracking." Information Fusion (2026).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S1566253526008870)]
  
- **EM-SDTrack:** Yimeng Shan, Haodi Wu, Wei Zheng, Xiaowei Ye, Shuai Wang, Yu Liang, Wei Hua, Chenxiao Dou, Malu Zhang.<br />
  "EM-SDTrack: Efficient Multi-Scale Spike-driven Tracking for Event Cameras." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2611.22700)] 
  [[code](https://github.com/YmShan/EM-SDTrack)]
  
- **SEPT:** Xiaokai Song, Zhang Li, Leqi Liu, Yibin Ye, Kun Wang, Xichao Teng.<br />
  "Selective Event Evidence and Persistent Temporal Priors for Event-Based Point Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2611.07713)] 
  [[code](https://github.com/sssxxxkkkk/SEPT)]
  
- **MAVT:** Ruke Xiong and Guixi Liu and Yinghao Li and Qian Lu and Yisong Xiao and Sen Li and Yi Zhang.<br />
  "MAVT: Modality-Specific Enhancement and Adaptive Fusion Screening for Video-Level Frame-Event Tracking." ESWA (2026).
  [[paper](https://www.sciencedirect.com/science/article/pii/S0957417426037218)]
  
- **TextBridge-Track:** He, Ziang and Tong, Ming and He, Chu and Fan, Yi and Chen, Xi and Fan, Shenghua.<br />
  "TextBridge-Track: Hierarchical Spatio-temporal Alignment for RGBE Tracking via CLIP’s Textual Guidance." TIP (2026).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11672227)] 
  [[code](https://github.com/RiverUp/TextBridge-Track)]
  
- **TDTrack:** Jiaqi Zhang, Rui Song, Jiaqiang Jiang, Jing Fan & Rui Yan .<br />
  "TDTrack: Adaptive Trajectory Prompt Encoding for Efficient Event-Based Single-Object Tracking." ICIC (2026).
  [[paper](https://link.springer.com/chapter/10.1007/978-981-92-3531-5_27)]
  
- **AE-UAV:** Zixin Jiang, Bing He, Chaoran Xiong, Zhenzhen Wang, Xin Zhao, Ling Pei.<br />
  "AE-UAV: An Air-to-Air Event-Based UAV Tracking Benchmark and a Real-Time Frequency-Domain Tracker." TGRS (2026).
  [[paper](https://arxiv.org/abs/2607.14726)] 
  [[code](https://github.com/MSP-xEN/AE-UAV)]
  
- **JEAT:** Haidong Wang, Hengxing Cai, Wanlei Li, Xiaogang Xiong, Renxin Zhong.<br />
  "Event-RGB Adaptive Tracking for Nighttime Highway Perception." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2607.11646)] 
  [[code](https://github.com/haidongwang96/SEHN)]
  
- **RELTrack:** Sara Alansari, et al.<br />
  "RELTrack: A language-guided RGB-event object tracking framework." Information Processing & Management (2026).
  [[paper](https://www.sciencedirect.com/science/article/pii/S0306457326003663)] 
  [[code](https://github.com/XXXXX/RELTrack)]
  
- **APRTrack:** Xiao Wang, Xufeng Lou, Zikang Yan, Lan Chen, Sibao Chen, Yaowei Wang, Yonghong Tian, Jin Tang.<br />
  "Active Adversarial Perturbation-driven Associative Memory Retrieval for RGB-Event Visual Object Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2606.26455)] 
  [[code](https://github.com/Event-AHU/OpenEvTracking)]
  
- **PSMTrack:** Shiao Wang, Xiao Wang, Duoqing Yang, Wenhao Zhang, Bo Jiang, Lin Zhu, Yonghong Tian, Bin Luo.<br />
  "Dynamic Pondering Sparsity-aware Mixture-of-Experts Transformer for Event Stream based Visual Object Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2605.06112)] 
  [[code](https://github.com/Event-AHU/OpenEvTracking)]
  
- **VETD220:** Qiu, Jiayu and Zhang, Yasheng and Zheng, Kaiyuan and Li, Pengju and Li, Jianan and Sun, Gege and Fang, Yuqiang.<br />
  "VETD220: A Visible-Event Benchmark and Baseline for Tracking Drones." TCSVT (2026).
  [[paper](https://ieeexplore.ieee.org/document/11458000)] 
  [[code](https://github.com/QiuuuJY/VETD220)]
  
- **FreqTrack:** Jinlin You, Muyu Li, Xudong Zhao.<br />
  "FreqTrack: Frequency Learning based Vision Transformer for RGB-Event Object Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2604.14526)]
  
- Jinlin You, Muyu Li, Xudong Zhao.<br />
  "Event-Adaptive State Transition and Gated Fusion for RGB-Event Object Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2604.13426)]
  
- **SOR-Track:** Dexing Huang, Shiao Wang, Fan Zhang, Xiao Wang.<br />
  "Spatial Orthogonal Refinement for Robust RGB-Event Visual Object Tracking." ICAIS and ISAS (2026).
  [[paper](https://arxiv.org/abs/2603.27913)] 
  [[code](https://github.com/Event-AHU/OpenEvTracking)]
  
- **APMTrack:** Shiao Wang, Xiao Wang, Haonan Zhao, Jiarui Xu, Bo Jiang, Lin Zhu, Xin Zhao, Yonghong Tian, Jin Tang.<br />
  "Decoupling Amplitude and Phase Attention in Frequency Domain for RGB-Event based Visual Object Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2601.01022)] 
  [[code](https://github.com/Event-AHU/OpenEvTracking)]
  
- **AlignTrack:** Chuanyu Sun; Jiqing Zhang; Yang Wang; YuanchenWang; Yutong Jiang; Baocai Yin; Xin Yang.<br />
  "AlignTrack: Top-Down Spatiotemporal Resolution Alignment for RGB-Event Visual Tracking." AAAI (2026).
  [[code](https://github.com/scy0712/AlignTrack)]
  
- **UREPtrack:** Lu, M.<br />
  "UREPtrack: single-branch PoolFormer for unified attention-free RGB-event visual object tracking." Vis Comput (2026).
  [[paper](https://doi.org/10.1007/s00371-025-04309-6)]

  
#### 2025
- **CRSOT:** Yabin Zhu, Xiao Wang, Chenglong Li, Bo Jiang, Lin Zhu, Zhixiang Huang, Yonghong Tian, Jin Tang.<br />
  "CRSOT: Cross-Resolution Object Tracking using Unaligned Frame and Event Cameras." TMM (2025).
  [[paper](https://arxiv.org/abs/2401.02826)] 
  [[code](https://github.com/Event-AHU/Cross_Resolution_SOT)]

- **CEUTrack & COESOT:** Chuanming Tang, Xiao Wang, Ju Huang, Bo Jiang, Lin Zhu, Jianlin Zhang, Yaowei Wang, Yonghong Tian.<br />
  "Revisiting Color-Event based Tracking: A Unified Network, Dataset, and Metric." PR (2025).
  [[paper](https://arxiv.org/abs/2211.11010)] 
  [[code](https://github.com/Event-AHU/COESOT)]
    
- **WTA:** Taha Razzaq, Asim Iqbal.<br />
  "Multimodal Neuromorphic Event-Frame Fusion in Domain-Generalized Vision Transformer for Dynamic Object Tracking." ICCVW (2025).
  [[paper](https://openaccess.thecvf.com/content/ICCV2025W/NeVi/papers/Razzaq_Multimodal_Neuromorphic_Event-Frame_Fusion_in_Domain-Generalized_Vision_Transformer_for_Dynamic_ICCVW_2025_paper.pdf)]

- **GUSEM:** Oussama Abdul Hay, Sara Alansari, Mohamad Alansari, Yahya Zweiri.<br />
  "Comparing Representations for Event Camera-based Visual Object Tracking." ICCVW (2025).
  [[paper](https://openaccess.thecvf.com/content/ICCV2025W/NeVi/html/Hay_Comparing_Representations_for_Event_Camera-based_Visual_Object_Tracking_ICCVW_2025_paper.html)]
  
- **HAD:** Yao Deng, Xian Zhong, Wenxuan Liu, Zhaofei Yu, Jingling Yuan, Tiejun Huang.<br />
  "HAD: Hierarchical Asymmetric Distillation to Bridge Spatio-Temporal Gaps in Event-Based Object Tracking." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2510.19560)]
  
- **UREPTrack:** Min Lu.<br />
  "UREPTrack: Unified RGB-Event Visual Tracking via PoolFormer Backbone." ArXiv (2025).
  [[paper](https://www.researchsquare.com/article/rs-7551764/v1)] 
  [[code](https://github.com/HamadYA/UREPTrack)]
  
- **ISTASTrack:** Siying Liu, Zikai Wang, Hanle Zheng, Yifan Hu, Xilin Wang, Qingkai Yang, Jibin Wu, Hao Guo, Lei Deng.<br />
  "ISTASTrack: Bridging ANN and SNN via ISTA Adapter for RGB-Event Tracking." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2509.09977)] 
  [[code](https://github.com/lsying009/ISTASTrack.git)]
  
- **AMTTrack & FELT v2:** Xiao Wang, Xufeng Lou, Shiao Wang, Ju Huang, Lan Chen, Bo Jiang.<br />
  "Long-Term Visual Object Tracking with Event Cameras: An Associative Memory Augmented Tracker and A Benchmark Dataset." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2403.05839)] 
  [[code](https://github.com/Event-AHU/FELT_SOT_Benchmark)]
  
- **TrackSSD-FEnet:** Keqi Liu, Rong Xiao, Deng Xiong, Yongsheng Sang & Jiancheng Lv.<br />
  "Joint Frame and Event Object Tracking via Non-causal State Space Duality." ICIC (2025).
  [[paper](https://link.springer.com/chapter/10.1007/978-981-96-9964-3_32)]
  
- **Mamba-FETrack V2:** Shiao Wang, Ju Huang, Qingchuan Ma, Jinfeng Gao, Chunyi Xu, Xiao Wang, Lan Chen, Bo Jiang.<br />
  "Mamba-FETrack V2: Revisiting State Space Model for Frame-Event based Visual Object Tracking." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2506.23783)] 
  [[code](https://github.com/Event-AHU/Mamba_FETrack)]
  
- **EMTrack:** Xu, Xianda and Jing, Shilong and Zhang, Zeshu and Chen, Chao and Guo, Guangsha and Lv, Hengyi and Zhao, Yuchen and Gu, Jialin.<br />
  "EMTrack: Event-guide Multimodal Transformer for Challenging Single Object Tracking." TGRS (2025).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11026009)] 
  [[code](https://github.com/lpsg555/EMTrack)]
  
- **MamTrack:** Chuanyu Sun, Jiqing Zhang, Yang Wang, Huilin Ge, qianchen xia, Baocai Yin, Xin Yang.<br />
  "Exploring Historical Information for RGBE Visual Tracking with Mamba." CVPR (2025).
  [[paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Sun_Exploring_Historical_Information_for_RGBE_Visual_Tracking_with_Mamba_CVPR_2025_paper.pdf)] 
  [[code](https://github.com/scy0712/MamTrack)]
  
- **SpikeFET.:** Jingjun Yang, Liangwei Fan, Jinpu Zhang, Xiangkai Lian, Hui Shen, Dewen Hu.<br />
  "Fully Spiking Neural Networks for Unified Frame-Event Object Tracking." NeurIPS (2025).
  [[paper](https://arxiv.org/abs/2505.20834)]
  
- **SFTrack:** Shiao Wang, Xiao Wang, Liye Jin, Bo Jiang, Lin Zhu, Lan Chen, Yonghong Tian, Bin Luo.<br />
  "Towards Low-Latency Event Stream-based Visual Object Tracking: A Slow-Fast Approach." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2505.12903)] 
  [[code](https://github.com/Event-AHU/SlowFast_Event_Track)]
  
- **FAEFTrack:** Shang, Xilong and Zeng, Zhaoyuan and Li, Xiaopeng and Fan, Cien and Jin, Weizheng.<br />
  "Improving Object Tracking Performances with Frequency Learning for Event Cameras." IEEE Sensors Journal(2025).
  [[paper](https://ieeexplore.ieee.org/abstract/document/10994255)]
  
- Qiang Chen, Xiao Wang, Haowen Wang, Bo Jiang, Lin Zhu, Dawei Zhang, Yonghong Tian, Jin Tang.<br />
  "Adversarial Attack for RGB-Event based Visual Object Tracking." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2504.14423)] 
  [[code](https://github.com/Event-AHU/Adversarial_Attack_Defense)]
  
- **HPL:** Wang, Mianzhao and Shi, Fan and Cheng, Xu and Chen, Shengyong.<br />
  "Prior Knowledge-Driven Hybrid Prompter Learning for RGB-Event Tracking." TCSVT (2025).
  [[paper](https://ieeexplore.ieee.org/document/10962221)]
  
- **SNNPTrack:** Ji, Yixi and Zhao, Qinghang and Liang, Yuping and Wu, Jinjian.<br />
  "SNNPTrack: Spiking Neural Network Based Prompt for High-Accuracy RGBE Tracking." ICASSP (2025).
  [[paper](https://ieeexplore.ieee.org/document/10889195)] 

- **SDTrack:** Yimeng Shan, Zhenbang Ren, Haodi Wu, Wenjie Wei, Rui-Jie Zhu, Shuai Wang, Dehao Zhang, Yichen Xiao, Jieyuan Zhang, Kexin Shi, Jingzhinan Wang, Jason K. Eshraghian, Haicheng Qu, Jiqing Zhang, Malu Zhang, Yang Yang.<br />
  "SDTrack: A Baseline for Event-based Tracking via Spiking Neural Networks." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2503.08703)] 

- **HDETrack V2:** Shiao Wang, Xiao Wang, Chao Wang, Liye Jin, Lin Zhu, Bo Jiang, Yonghong Tian, Jin Tang.<br />
  "Event Stream-based Visual Object Tracking: HDETrack V2 and A High-Definition Benchmark." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2502.05574)] 
  [[code](https://github.com/Event-AHU/EventVOT_Benchmark)]

- **TENet:** Pengcheng Shao, Tianyang Xu, Zhangyong Tang, Linze Li, Xiao-Jun Wu, Josef Kittler.<br />
  "TENet: Targetness Entanglement Incorporating with Multi-Scale Pooling and Mutually-Guided Fusion for RGB-E Object Tracking." NN (2025).
  [[paper](https://arxiv.org/abs/2405.05004)] 
  [[code](https://github.com/SSSpc333/TENet)]
  
#### 2024
- **CSAM:** Tianlu Zhang, Kurt Debattista, Qiang Zhang, Guiguang Ding, Jungong Han.<br />
  "Revisiting motion information for RGB-Event tracking with MOT philosophy." NeurIPS (2024).
  [[paper](https://openreview.net/forum?id=bzGAELYOyL)] 

- **GM-LSTM:** Jiqing Zhang, Bo Dong, Yingkai Fu, Yuanchen Wang, Xiaopeng Wei, Baocai Yin & Xin Yang.<br />
  "A Universal Event-Based Plug-In Module for Visual Object Tracking in Degraded Conditions." IJCV (2024).
  [[paper](https://link.springer.com/article/10.1007/s11263-023-01959-8)] 
  
- **GS-EVT:** Tao Liu, Runze Yuan, Yi'ang Ju, Xun Xu, Jiaqi Yang, Xiangting Meng, Xavier Lagorce, Laurent Kneip.<br />
  "GS-EVT: Cross-Modal Event Camera Tracking based on Gaussian Splatting." ArXiv (2024).
  [[paper](https://arxiv.org/abs/2409.19228)] 

- **DS-MESA:** Pengcheng Shao, Tianyang Xu, Xuefeng Zhu, Xiaojun Wu, Josef Kittler.<br />
  "Dynamic Subframe Splitting and Spatio-Temporal Motion Entangled Sparse Attention for RGB-E Tracking." ArXiv (2024).
  [[paper](https://arxiv.org/abs/2409.17560)] 

- **BlinkTrack:** Yichen Shen, Yijin Li, Shuo Chen, Guanglin Li, Zhaoyang Huang, Hujun Bao, Zhaopeng Cui, Guofeng Zhang.<br />
  "BlinkTrack: Feature Tracking over 100 FPS via Events and Images." ArXiv (2024).
  [[paper](https://arxiv.org/abs/2409.17981)] 

- **FE-TAP:** Jiaxiong Liu, Bo Wang, Zhen Tan, Jinpu Zhang, Hui Shen, Dewen Hu.<br />
  "Tracking Any Point with Frame-Event Fusion Network at High Frame Rate." ArXiv (2024).
  [[paper](https://arxiv.org/abs/2409.11953)] 
  [[code](https://github.com/ljx1002/FE-TAP)]

- **MambaEVT:** Xiao Wang, Chao wang, Shiao Wang, Xixi Wang, Zhicheng Zhao, Lin Zhu, Bo Jiang.<br />
  "MambaEVT: Event Stream based Visual Object Tracking using State Space Model." ArXiv (2024).
  [[paper](https://arxiv.org/abs/2408.10487)] 
  [[code](https://github.com/Event-AHU/MambaEVT)]

- **eMoE-Tracker:** Yucheng Chen, Lin Wang.<br />
  "eMoE-Tracker: Environmental MoE-based Transformer for Robust Event-guided Object Tracking." ArXiv (2024).
  [[paper](https://arxiv.org/abs/2406.20024)] 
  [[code](https://vlislab22.github.io/eMoE-Tracker/)]

- **ED-DCFNet:** Raz Ramon, Hadar Cohen-Duwek, Elishai Ezra Tsur.<br />
  "ED-DCFNet: An Unsupervised Encoder-decoder Neural Model for Event-driven Feature Extraction and Object Tracking." CVPRW (2024).
  [[paper](https://openaccess.thecvf.com/content/CVPR2024W/EVW/papers/Ramon_ED-DCFNet_An_Unsupervised_Encoder-decoder_Neural_Model_for_Event-driven_Feature_Extraction_CVPRW_2024_paper.pdf)] 
  [[code](https://github.com/NBELab/UnsupervisedTracking)]
  
- **Mamba-FETrack:** Ju Huang, Shiao Wang, Shuai Wang, Zhe Wu, Xiao Wang, Bo Jiang.<br />
  "Mamba-FETrack: Frame-Event Tracking via State Space Model." PRCV (2024).
  [[paper](https://arxiv.org/abs/2404.18174)] 
  [[code](https://github.com/Event-AHU/Mamba_FETrack)]

- **AMTTrack & FELT:** Xiao Wang, Ju Huang, Shiao Wang, Chuanming Tang, Bo Jiang, Yonghong Tian, Jin Tang, Bin Luo.<br />
  "Long-term Frame-Event Visual Tracking: Benchmark Dataset and Baseline." ArXiv (2024).
  [[paper](https://arxiv.org/pdf/2403.05839v1)] 
  [[code](https://github.com/Event-AHU/FELT_SOT_Benchmark)]

- **HDETrack:** Xiao Wang, Shiao Wang, Chuanming Tang, Lin Zhu, Bo Jiang, Yonghong Tian, Jin Tang.<br />
  "Event Stream-based Visual Object Tracking: A High-Resolution Benchmark Dataset and A Novel Baseline." CVPR (2024).
  [[paper](https://arxiv.org/abs/2309.14611)] 
  [[code](https://github.com/Event-AHU/EventVOT_Benchmark)]

- **MMHT:** Hongze Sun, Rui Liu, Wuque Cai, Jun Wang, Yue Wang, Huajin Tang, Yan Cui, Dezhong Yao, Daqing Guo.<br />
  "Reliable Object Tracking by Multimodal Hybrid Feature Extraction and Transformer-Based Fusion." ArXiv (2024).
  [[paper](https://arxiv.org/abs/2405.17903)] 


#### 2023
- Zhiyu Zhu, Junhui Hou, Dapeng Oliver Wu.<br />
  "Cross-modal Orthogonal High-rank Augmentation for RGB-Event Transformer-trackers." ICCV (2023).
  [[paper](https://arxiv.org/abs/2307.04129)] 
  [[code](https://github.com/ZHU-Zhiyu/High-Rank_RGB-Event_Tracker)]

- **AFNet:** Jiqing Zhang, Yuanchen Wang, Wenxi Liu, Meng Li, Jinpeng Bai, Baocai Yin, Xin Yang.<br />
  "Frame-Event Alignment and Fusion Network for High Frame Rate Tracking." CVPR (2023).
  [[paper](https://arxiv.org/abs/2305.15688)] 
  [[code](https://github.com/Jee-King/AFNet)]

- **VisEvent & RT-MDNet:** Xiao Wang, Jianing Li, Lin Zhu, Zhipeng Zhang, Zhe Chen, Xin Li, Yaowei Wang, Yonghong Tian, Feng Wu.<br />
  "VisEvent: Reliable Object Tracking via Collaboration of Frame and Event Flows." TC (2023).
  [[paper](https://arxiv.org/abs/2108.05015)] 
  [[code](https://github.com/wangxiao5791509/VisEvent_SOT_Benchmark)]

#### 2022
- **Event-tracking:** Zhiyu Zhu, Junhui Hou, Xianqiang Lyu.<br />
  "Learning Graph-embedded Key-event Back-tracing for Object Tracking in Event Clouds." NeurIPS (2022).
  [[paper](https://dl.acm.org/doi/10.5555/3600270.3600812)] 
  [[code](https://github.com/ZHU-Zhiyu/Event-tracking)]

- **STNet:** Jiqing Zhang, Bo Dong, Haiwei Zhang, Jianchuan Ding, Felix Heide, Baocai Yin, Xin Yang.<br />
  "Spiking Transformers for Event-based Single Object Tracking." CVPR (2022).
  [[paper](https://ieeexplore.ieee.org/document/9879994)] 
  [[code](https://github.com/Jee-King/CVPR2022_STNet)]


#### 2021
- **CDFI:** Jiqing Zhang, Xin Yang, Yingkai Fu, Xiaopeng Wei, Baocai Yin, Bo Dong.<br />
  "Object Tracking by Jointly Exploiting Frame and Event Domain." ICCV (2021).
  [[paper](https://openaccess.thecvf.com/content/ICCV2021/papers/Zhang_Object_Tracking_by_Jointly_Exploiting_Frame_and_Event_Domain_ICCV_2021_paper.pdf)]

- **CFE:** Jiqing Zhang, Kai Zhao, Bo Dong, Yingkai Fu, Yuxin Wang, Xin Yang, Baocai Yin.<br />
  "Multi-domain Collaborative Feature Representation for Robust Visual Object Tracking." The Visual Computer (2021).
  [[paper](https://arxiv.org/abs/2108.04521)]


## RGBD Tracking
### Datasets
| Dataset | Pub. & Date  | WebSite | Introduction |
|:-----:|:-----:|:-----:|:-----:|
|  [PTB](https://vision.princeton.edu/projects/2013/tracking/paper.pdf)   |   ICCV-2013   |  [PTB](https://tracking.cs.princeton.edu/index.html)  |  100 sequences  |  
|  [STC](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=8026575)   |   TC-2018   |  [STC](https://beardatashare.bham.ac.uk/dl/fiVnhJRjkyNN8QjSAoiGSiBY/RGBDdataset.zip)  |  36 sequences  |  
|  [CDTB](https://arxiv.org/pdf/1907.00618.pdf)   |   ICCV-2019  |  [CDTB](https://www.votchallenge.net/vot2019/dataset.html)  |  80 sequences  |  
|  [VOT-RGBD 2019/2020/2021](https://openaccess.thecvf.com/content_ICCVW_2019/papers/VOT/Kristan_The_Seventh_Visual_Object_Tracking_VOT2019_Challenge_Results_ICCVW_2019_paper.pdf)   |   ICCVW-2019  |  [VOT-RGBD 2019](https://votchallenge.net/vot2019/dataset.html)  | VOT-RGBD 2019, 2020, and 2021 are based on CDTB |    
|  [DepthTrack](https://arxiv.org/abs/2108.13962)   |   ICCV-2021   |  [DepthTrack](http://doi.org/10.5281/zenodo.4716441)  |  200 sequences  |  
|  [VOT-RGBD 2022](https://link.springer.com/chapter/10.1007/978-3-031-25085-9_25)   |   ECCVW-2022  |  [VOT-RGBD 2022](https://votchallenge.net/vot2022/dataset.html)  | VOT-RGBD 2022 is based on CDTB and DepthTrack |  
|  [RGBD1K](https://arxiv.org/abs/2208.09787)   |   AAAI-2023   |  [RGBD1K](https://github.com/xuefeng-zhu5/RGBD1K)  |   1,050 sequences, 2.5M frames |  
|  [DTTD](https://arxiv.org/abs/2302.05991)   |   CVPR Workshops-2023   |  [DTTD](https://github.com/augcog/DTTDv1)  | 103 scenes, 55691 frames   |  
|  [ARKitTrack](https://arxiv.org/abs/2303.13885)   |   CVPR-2023   |  [ARKitTrack](https://arkittrack.github.io)  |  300 RGB-D sequences, 455 targets, 229.7K video frames  |  
|  [UWRGBD1k](https://www.sciencedirect.com/science/article/abs/pii/S003132032600453X)   |   PR-2026   |  [UWRGBD1k](https://github.com/yan245836977/UWRGBD1k)  |  1,223 RGB-D video sequences consisting of 641.76k frames and 15 challenging attributes  | 

### Papers
#### 2026
- **FMATrack:** Dawei Zhang, et al.<br />
  "A frequency mixing single-stream framework with LoRA prompt tuning for RGBD tracking." Neurocomputing (2026).
  [[paper](https://www.sciencedirect.com/science/article/pii/S0925231226014803)]
  
- **MICTracker:** Xuefeng Zhu, Tianyang Xu, Yifan Pan, Xiao-Jun Wu & Josef Kittler .<br />
  "MICTracker: Modality Informativeness Controlled Multi-modal Fusion
for Adaptive RGB-D Visual Tracking." IJCV (2026).
  [[paper](https://link.springer.com/article/10.1007/s11263-026-03048-y)]
  
- **FMATrack:** Dawei Zhang and Kaiwei Jiang and Zhou Ou and Yufan Zhu and Zenan Zhou and Xiaowei He and Zhonglong Zheng and Jun Zhang.<br />
  "A frequency mixing single-stream framework with LoRA prompt tuning for RGBD tracking." Neurocomputing (2026).
  [[paper](https://www.sciencedirect.com/science/article/pii/S0925231226014803)]
  
- **DPTracker:** Junzhe Zhao and Jintao Su and Ye Liu and Jun Liu and Miaohui Wang.<br />
  "DPTracker: DYNAMIC PROMPTER FOR RGB-D Tracking." PRL (2026).
  [[paper](https://www.sciencedirect.com/science/article/pii/S0167865526001224)] 
  [[code](https://github.com/neilzhao996/DPTracker)]
  
- **UWRGBD1k:** Kaixiang Yan and Wenhua Qian and Cong Bi and Peng Liu.<br />
  "UWRGBD1k: a large-scale RGBD dataset of underwater object tracking." Pattern Recognition (2026).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S003132032600453X)] 
  [[code](https://github.com/yan245836977/UWRGBD1k)]
  
- **AMTrack:** Ge Ying; Dawei Zhang; Chengzhuan Yang; Wei Liu;Sang-Woon Jeon; Hua Wang; Changqin Huang; ZhonglongZheng.<br />
  "Exploiting All Mamba Fusion for Efficient RGB-D Tracking." AAAI (2026).
  [[paper](https://ojs.aaai.org/index.php/AAAI/article/view/38195)]

#### 2025
- **RDT-TEF:** Long Gao and Yuze Ke and Wanlin Zhao and Yang Zhang and Yan Jiang and Gang He and Yunsong Li.<br />
  "RGB-D visual object tracking with transformer-based multi-modal feature fusion." Knowledge-Based Systems (2025).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S0950705125005775?via%3Dihub)]
  
- **HMAD:** Boyue Xu, Yi Xu, Ruichao Hou, Jia Bei, Tongwei Ren, Gangshan Wu.<br />
  "RGB-D Tracking via Hierarchical Modality Aggregation and Distribution Network." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2504.17595)]
  
#### 2024
- **DAMT:** Yifan Pan, Tianyang Xu, Xue-Feng Zhu, Xiaoqing Luo, Xiao-Jun Wu & Josef Kittler .<br />
  "Learning Explicit Modulation Vectors for Disentangled Transformer Attention-Based RGB-D Visual Tracking." ICPR (2024).
  [[paper](https://link.springer.com/chapter/10.1007/978-3-031-78444-6_22)] 

- **3DPT:** Bocen Li, Yunzhi Zhuge, Shan Jiang, Lijun Wang, Yifan Wang, Huchuan Lu.<br />
  "3D Prompt Learning for RGB-D Tracking." ACCV (2024).
  [[paper](https://openaccess.thecvf.com/content/ACCV2024/html/Li_3D_Prompt_Learning_for_RGB-D_Tracking_ACCV_2024_paper.html)] 

- **UBPT:** Ou, Zhou and Zhang, Dawei and Ying, Ge and Zheng, Zhonglong.<br />
  "UBPT: Unidirectional and Bidirectional Prompts for RGBD Tracking." IEEE Sensors Journal (2024).
  [[paper](https://ieeexplore.ieee.org/document/10706817)] 

- **L2FIG-Tracker:** Jintao Su, Ye Liu, Shitao Song .<br />
  "L2FIG-Tracker: L2-Norm Based Fusion with Illumination Guidance for RGB-D Object Tracking." PRCV (2024).
  [[paper](https://link.springer.com/chapter/10.1007/978-981-97-8493-6_10)] 

- **Depth Attention:** Yu Liu, Arif Mahmood, Muhammad Haris Khan.<br />
  "Depth Attention for Robust RGB Tracking." ACCV (2024).
  [[paper](https://arxiv.org/abs/2410.20395)] 
  [[code](https://github.com/LiuYuML/Depth-Attention)]

- **DepthRefiner:** Lai, Simiao and Wang, Dong and Lu, Huchuan.<br />
  "DepthRefiner: Adapting RGB Trackers to RGBD Scenes via Depth-Fused Refinement." ICME (2024).
  [[paper](https://ieeexplore.ieee.org/document/10687717)] 

- **TABBTrack:** Ge Ying and Dawei Zhang and Zhou Ou and Xiao Wang and Zhonglong Zheng.<br />
  "Temporal adaptive bidirectional bridging for RGB-D tracking." PR (2024).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S0031320324008045)] 

- **AMATrack:** Ye, Ping and Xiao, Gang and Liu, Jun.<br />
  "AMATrack: A Unified Network With Asymmetric Multimodal Mixed Attention for RGBD Tracking." IEEE TIM (2024).
  [[paper](https://ieeexplore.ieee.org/abstract/document/10623547)] 

- **SSLTrack:** Xue-Feng Zhu, Tianyang Xu, Sara Atito, Muhammad Awais,
Xiao-Jun Wu, Zhenhua Feng, Josef Kittler.<br />
  "Self-supervised learning for RGB-D object tracking." PR (2024).
  [[paper](https://www.sciencedirect.com/science/article/pii/S0031320324002942)] 

- **VADT:** Zhang, Guangtong and Liang, Qihua and Mo, Zhiyi and Li, Ning and Zhong, Bineng.<br />
  "Visual Adapt for RGBD Tracking." ICASSP (2024).
  [[paper](https://ieeexplore.ieee.org/document/10447728)] 

- **FECD:** Xue-Feng Zhu, Tianyang Xu, Xiao-Jun Wu, Josef Kittler.<br />
  "Feature enhancement and coarse-to-fine detection for RGB-D tracking." PRL (2024).
  [[paper](https://www.sciencedirect.com/science/article/pii/S0167865524000412)] 

- **CDAAT:** Xue-Feng Zhu, Tianyang Xu, Xiao-Jun Wu, Zhenhua Feng, Josef Kittler.<br />
  "Adaptive Colour-Depth Aware Attention for RGB-D Object Tracking." SPL (2024).
  [[paper](https://ieeexplore.ieee.org/document/10472092/)] 
  [[code](https://github.com/xuefeng-zhu5/CDAAT)]


#### 2023
- **SPT:** Xue-Feng Zhu, Tianyang Xu, Zhangyong Tang, Zucheng Wu, Haodong Liu, Xiao Yang, Xiao-Jun Wu, Josef Kittler.<br />
  "RGBD1K: A Large-scale Dataset and Benchmark for RGB-D Object Tracking." AAAI (2023).
  [[paper](https://arxiv.org/pdf/2208.09787.pdf)] 
  [[code](https://github.com/xuefeng-zhu5/RGBD1K)]

- **EMT:** Yang, Jinyu and Gao, Shang and Li, Zhe and Zheng, Feng and Leonardis, Ale\v{s}.<br />
  "Resource-Effcient RGBD Aerial Tracking." CVPR (2023).
  [[paper](https://ieeexplore.ieee.org/document/10204937/)] 
  [[code](https://github.com/yjybuaa/RGBDAerialTracking)]

#### 2022
- **Track-it-in-3D:** Jinyu Yang, Zhongqun Zhang, Zhe Li, Hyung Jin Chang, Aleš Leonardis, Feng Zheng.<br />
  "Towards Generic 3D Tracking in RGBD Videos: Benchmark and Baseline." ECCV  (2022).
  [[paper](https://link.springer.com/chapter/10.1007/978-3-031-20047-2_7)] 
  [[code](https://github.com/yjybuaa/Track-it-in-3D)]

- **DMTracker:** Shang Gao, Jinyu Yang, Zhe Li, Feng Zheng, Aleš Leonardis, Jingkuan Song.<br />
  "Learning Dual-Fused Modality-Aware Representations for RGBD Tracking." ECCVW (2022).
  [[paper](https://arxiv.org/abs/2211.03055)] 


#### 2021

- **DeT:** Song Yan, Jinyu Yang, Jani Käpylä, Feng Zheng, Aleš Leonardis, Joni-Kristian Kämäräinen.<br />
  "DepthTrack: Unveiling the Power of RGBD Tracking." ICCV (2021).
  [[paper](https://arxiv.org/abs/2108.13962)] 
  [[code](https://github.com/xiaozai/DeT)]

- **TSDM:** Pengyao Zhao, Quanli Liu, Wei Wang and Qiang Guo.<br />
  "TSDM: Tracking by SiamRPN++ with a Depth-refiner and a Mask-generator." ICPR (2021).
  [[paper](https://arxiv.org/ftp/arxiv/papers/2005/2005.04063.pdf)] 
  [[code](https://github.com/lql-team/TSDM)]

- **3s-RGBD:** Feng Xiao, Qiuxia Wu, Han Huang.<br />
  "Single-scale siamese network based RGB-D object tracking with adaptive bounding boxes." Neurocomputing (2021).
  [[paper](https://www.sciencedirect.com/science/article/pii/S0925231221005439)] 
  

#### 2020
- **DAL:** Yanlin Qian, Alan Lukezic, Matej Kristan, Joni-Kristian Kämäräinen, Jiri Matas.<br />
  "DAL : A deep depth-aware long-term tracker." ICPR (2020).
  [[paper](https://arxiv.org/abs/1912.00660)] 
  [[code](https://github.com/xiaozai/DAL)]

- **RF-CFF:** Yong Wang, Xian Wei, Hao Shen, Lu Ding, Jiuqing Wan.<br />
  "Robust fusion for RGB-D tracking using CNN features." Applied Soft Computing Journal (2020).
  [[paper](https://www.sciencedirect.com/science/article/pii/S1568494620302428)] 

- **SiamOC:** Wenli Zhang, Kun Yang, Yitao Xin, Rui Meng.<br />
  "An Occlusion-Aware RGB-D Visual Object Tracking Method Based on Siamese Network." ICSP (2020).
  [[paper](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=9320907)] 

- **WCO:** Weichun Liu, Xiaoan Tang, Chengling Zhao.<br />
  "Robust RGBD Tracking via Weighted Convlution Operators." Sensors (2020).
  [[paper](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=8950173/)] 

#### 2019
- **OTR:** Ugur Kart, Alan Lukezic, Matej Kristan, Joni-Kristian Kamarainen, Jiri Matas.<br />
  "Object Tracking by Reconstruction with View-Specific Discriminative Correlation Filters." CVPR (2019).
  [[paper](https://openaccess.thecvf.com/content_CVPR_2019/papers/Kart_Object_Tracking_by_Reconstruction_With_View-Specific_Discriminative_Correlation_Filters_CVPR_2019_paper.pdf)] 
  [[code](https://github.com/ugurkart/OTR)]

- **H-FCN:** Ming-xin Jiang, Chao Deng, Jing-song Shan, Yuan-yuan Wang, Yin-jie Jia, Xing Sun.<br />
  "Hierarchical multi-modal fusion FCN with attention model for RGB-D tracking." Information Fusion (2019).
  [[paper](https://www.sciencedirect.com/science/article/pii/S1566253517306784)] 

- Kuai, Yangliu and Wen, Gongjian and Li, Dongdong and Xiao, Jingjing.<br />
  "Target-Aware Correlation Filter Tracking in RGBD Videos." IEEE Sensors Journal (2019).
  [[paper](https://ieeexplore.ieee.org/abstract/document/8752050)] 

- **RGBD-OD:** Yujun Xie, Yao Lu, Shuang Gu.<br />
  "RGB-D Object Tracking with Occlusion Detection." CIS (2019).
  [[paper](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=9023755)] 

- **3DMS:** Alexander Gutev, Carl James Debono.<br />
  "Exploiting Depth Information to Increase Object Tracking Robustness." ICST (2019).
  [[paper](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=8861628/)] 

- **CA3DMS:** Ye Liu, Xiao-Yuan Jing, Jianhui Nie, Hao Gao, Jun Liu, Guo-Ping Jiang.<br />
  "Context-Aware Three-Dimensional Mean-Shift With Occlusion Handling for Robust Object Tracking in RGB-D Videos." TMM (2019).
  [[paper](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=8425768)] 
  [[code](https://github.com/yeliu2013/ca3dms-toh)]

- **Depth-CCF:** Guanqun Li, Lei Huang, Peichang Zhang, Qiang Li, YongKai Huo.<br />
  "Depth Information Aided Constrained correlation Filter for Visual Tracking." GSKI  (2019).
  [[paper](https://iopscience.iop.org/article/10.1088/1755-1315/234/1/012005)] 


#### 2018
- **STC:** Jingjing Xiao, Rustam Stolkin, Yuqing Gao, Aleš Leonardis.<br />
  "Robust Fusion of Color and Depth Data for RGB-D Target Tracking Using Adaptive Range-Invariant Depth Models and Spatio-Temporal Consistency Constraints." TC (2018).
  [[paper](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=8026575)] 
  [[code](https://github.com/shine636363/RGBDtracker)]

- Kart, Uğur and Kämäräinen, Joni-Kristian and Matas, Jiří.<br />
  "How to Make an RGBD Tracker ?." ECCVW (2018).
  [[paper](https://link.springer.com/chapter/10.1007/978-3-030-11009-3_8)] 
  [[code](https://github.com/ugurkart/rgbdconverter)]

- Jiaxu Leng, Ying Liu.<br />
  "Real-Time RGB-D Visual Tracking With Scale Estimation and Occlusion Handling." IEEE Access (2018).
  [[paper](https://ieeexplore.ieee.org/document/8353501)] 

- **DM-DCF:** Uğur Kart, Joni-Kristian Kämäräinen, Jiří Matas, Lixin Fan, Francesco Cricri.<br />
  "Depth Masked Discriminative Correlation Filter." ICPR (2018).
  [[paper](https://arxiv.org/pdf/1802.09227.pdf)] 

- **OACPF:** Yayu Zhai, Ping Song, Zonglei Mou, Xiaoxiao Chen, Xiongjun Liu.<br />
  "Occlusion-Aware Correlation Particle FilterTarget Tracking Based on RGBD Data." Access (2018).
  [[paper](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=8463446)] 

- **RT-KCF:** Han Zhang, Meng Cai, Jianxun Li.<br />
  "A Real-time RGB-D tracker based on KCF." CCDC (2018).
  [[paper](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=8407972)] 

#### 2017
- **ODIOT:** Wei-Long Zheng, Shan-Chun Shen, Bao-Liang Lu.<br />
  "Online Depth Image-Based Object Tracking with Sparse Representation and Object Detection." Neural Process Letters (2017).
  [[paper](https://link.springer.com/content/pdf/10.1007/s11063-016-9509-y.pdf)] 

- **ROTSL:** Zi-ang Ma, Zhi-yu Xiang.<br />
  "Robust Object Tracking with RGBD-based Sparse Learning." ITEE  (2017).
  [[paper](https://link.springer.com/article/10.1631/FITEE.1601338)] 

#### 2016

- **DLS:** Ning An, Xiao-Guang Zhao, Zeng-Guang Hou.<br />
  "Online RGB-D Tracking via Detection-Learning-Segmentation." ICPR  (2016).
  [[paper](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=7899805)] 

- **DS-KCF_shape:** Sion Hannuna, Massimo Camplani, Jake Hall, Majid Mirmehdi, Dima Damen, Tilo Burghardt, Adeline Paiement, Lili Tao.<br />
  "DS-KCF: A Real-time Tracker for RGB-D Data." RTIP (2016).
  [[paper](https://link.springer.com/content/pdf/10.1007/s11554-016-0654-3.pdf)] 
  [[code](https://github.com/mcamplan/DSKCF_JRTIP2016)]

- **3D-T:** Adel Bibi, Tianzhu Zhang, Bernard Ghanem.<br />
  "3D Part-Based Sparse Tracker with Automatic Synchronization and Registration." CVPR  (2016).
  [[paper](https://www.cv-foundation.org/openaccess/content_cvpr_2016/papers/Bibi_3D_Part-Based_Sparse_CVPR_2016_paper.pdf)] 
  [[code](https://github.com/adelbibi/3D-Part-Based-Sparse-Tracker-with-Automatic-Synchronization-and-Registration)]

- **OAPF:** Kourosh Meshgia, Shin-ichi Maedaa, Shigeyuki Obaa, Henrik Skibbea, Yu-zhe Lia, Shin Ishii.<br />
  "Occlusion Aware Particle Filter Tracker to Handle Complex and Persistent Occlusions." CVIU  (2016).
  [[paper](http://ishiilab.jp/member/meshgi-k/files/ai/prl14/OAPF.pdf)] 

#### 2015
- **CDG:** Huizhang Shi, Changxin Gao, Nong Sang.<br />
  "Using Consistency of Depth Gradient to Improve Visual Tracking in RGB-D sequences." CAC (2015).
  [[paper](https://ieeexplore.ieee.org/document/7382555)] 

- **DS-KCF:** Massimo Camplani, Sion Hannuna, Majid Mirmehdi, Dima Damen, Adeline Paiement, Lili Tao, Tilo Burghardt.<br />
  "Real-time RGB-D Tracking with Depth Scaling Kernelised Correlation Filters and Occlusion Handling." BMVC (2015).
  [[paper](https://core.ac.uk/reader/78861956)] 
  [[code](https://github.com/mcamplan/DSKCF_BMVC2015)]

- **DOHR:** Ping Ding, Yan Song.<br />
  "Robust Object Tracking Using Color and Depth Images with a Depth Based Occlusion Handling and Recovery." FSKD (2015).
  [[paper](https://ieeexplore.ieee.org/document/7382068)] 

- **ISOD:** Yan Chen, Yingju Shen, Xin Liu, Bineng Zhong.<br />
  "3D Object Tracking via Image Sets and Depth-Based Occlusion Detection." SP  (2015).
  [[paper](https://www.sciencedirect.com/science/article/pii/S0165168414004204)] 

- **OL3DC:** Bineng Zhong, Yingju Shen, Yan Chen, Weibo Xie, Zhen Cui, Hongbo Zhang, Duansheng Chen ,Tian Wang, Xin Liu, Shujuan Peng, Jin Gou, Jixiang Du, Jing Wang, Wenming Zheng.<br />
  "Online Learning 3D Context for Robust Visual Tracking." Neurocomputing  (2015).
  [[paper](https://www.sciencedirect.com/science/article/pii/S0925231214013757)] 


#### 2014
- **MCBT:** Qi Wang, Jianwu Fang, Yuan Yuan. Multi-Cue Based Tracking.<br />
  "Multi-Cue Based Tracking." Neurocomputing  (2014).
  [[paper](http://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.700.8771&rep=rep1&type=pdf)] 

#### 2013
- **PT:** Shuran Song, Jianxiong Xiao.<br />
  "Tracking Revisited using RGBD Camera: Unified Benchmark and Baselines." ICCV (2013).
  [[paper](https://ieeexplore.ieee.org/document/6751138)] 
  [[code](https://tracking.cs.princeton.edu/index.html)]

#### 2012

- Matteo Munaro, Filippo Basso and Emanuele Menegatti
.<br />
  "Tracking people within groups with RGB-D data." IROS (2012).
  [[paper](https://ieeexplore.ieee.org/abstract/document/6385772/)] 

- **AMCT:** Germán Martín García, Dominik Alexander Klein, Jörg Stückler, Simone Frintrop, Armin B. Cremers.<br />
  "Adaptive Multi-cue 3D Tracking of Arbitrary Objects." JDOS (2012).
  [[paper](https://link.springer.com/chapter/10.1007/978-3-642-32717-9_36)] 

## RGBT Tracking
### Datasets
| Dataset | Pub. & Date  | WebSite | Introduction |
|:-----:|:-----:|:-----:|:-----:|
|  [GTOT](https://ieeexplore.ieee.org/abstract/document/7577747)   |   TIP-2016   |  [GTOT](https://pan.baidu.com/s/1QNidEo-HepRaS6OIZr7-Cw)  |  50 video pairs, 1.5W frames |  
|  [RGBT210](https://dl.acm.org/doi/10.1145/3123266.3123289)   |   ACM MM-2017   |  [RGBT210](https://drive.google.com/file/d/0B3i2rdXLNbdUTkhsLVRwcTBTMlU/view?resourcekey=0-vytg_w3hqlQfLhoiS2J8Dg)  |  210 video pairs  |  
|  [RGBT234](https://arxiv.org/abs/1805.08982)   |   PR-2018   |  [RGBT234](https://sites.google.com/view/ahutracking001/)  |   234 video pairs, the extension of RGBT210  |  
|  [LasHeR](https://arxiv.org/pdf/2104.13202.pdf)   |   TIP-2021  |  [LasHeR](https://github.com/BUGPLEASEOUT/LasHeR)  | 1224 video pairs, 730K frames  |  
|  [VTUAV](https://arxiv.org/pdf/2204.04120.pdf)   |   CVPR-2022   |  [VTUAV](https://zhang-pengyu.github.io/DUT-VTUAV/)  |  Visible-thermal UAV tracking, 500 sequences, 1.7 million high-resolution frame pairs |  
|  [MMRGBT](https://link.springer.com/article/10.1007/s11263-024-02311-4)   |   IJCV-2024   |  [MMRGBT](https://github.com/Alexadlu/Modality-missing-RGBT-Tracking)  | three modality-missing RGBT tracking datasets based on the previously collected datasets: RGBT234-Miss, LasHeR245-Miss, and VTUAV176-Miss   | 
|  [MV-RGBT](https://arxiv.org/abs/2405.00168)   |   TIP-2025   |  [MV-RGBT](https://github.com/Zhangyong-Tang/MoETrack)  | 122 video pairs, 89.9K frames   |  
|  [NOT-156](https://ieeexplore.ieee.org/abstract/document/10938642)   | TGRS-2025 | [NOT-156](http://rsidea.whu.edu.cn/NOT156_dataset.htm) | 156 videos with low-light image and thermal infrared |  
|  [UniRTL](https://www.sciencedirect.com/science/article/pii/S0031320324007350)   |   PR-2025   |  [UniRTL](https://github.com/Liamzh0331/Unismot)  | a universal RGBT and low-light benchmark, 3 × 626 videos for SOT, 3 × 50 videos for MOT, 474.2K frames   | 
|  [LUART](https://github.com/NOP1224/Unaligned_RGBT_Tracking/blob/main/Unaligned_UAV_RGBT_Tracking__A_Largescale_Benchmark_and_A_Novel_Approach_AAAI_CRC.pdf)   |   AAAI-2026   |  [LUART](https://github.com/NOP1224/Unaligned_RGBT_Tracking)  | 1,453 video pairs,42 categories,1.02M frames   | 
|  [CM-UOT](https://arxiv.org/abs/2607.18768)   |  arXiv-2026 | [CM-UOT](https://github.com/hongsmile365/sarla-)  | 1,079 cross-modal sequences,over 671K frames | 
|  [DRGBT-1K](https://arxiv.org/abs/2607.19772) | arXiv-2026 | [DRGBT-1K](https://github.com/zhaodongAH/DRGBT-1K)  | 1,045 sequences with a total of 795K frame pairs | 
|  [UAVTrack-110k](https://arxiv.org/abs/2612.20001) | arXiv-2026 | [UAVTrack-110k](https://arxiv.org/abs/2612.20001)  | 252 synchronized sequence pairs and 114,771 paired frames | 
|  [U3-RGBT](https://arxiv.org/abs/2612.44408)   |   arXiv-2026   | [U3-RGBT](https://github.com/983632847/Awesome-Multimodal-Object-Tracking) | The first unaligned RGBT UAV-Anti-UAV tracking benchmark, comprising 210 paired RGB-TIR video sequences totaling 282 K frames. |  

### Papers
#### 2027
- **OTSID:** Shenghui Huang, Juanfeng Yang, Yuqi Wang, Lingwei Dang, Shuai Tang, Qingxin Xiao, Longkun Zou, Ke Chen, Qingyao Wu.<br />
  "Beyond Missing Modalities: A Dynamic Target-Evidence Degradation Benchmark and Observability-Tempered State Innovation Diffusion for RGB-T Tracking." AAAI (2027).
  [[paper](https://arxiv.org/abs/2612.08791)]

#### 2026
- **U3-RGBT:** Chunhui Zhang, Zhilong Zhang, Chengwei Li, Xiaoyang Lin, Jiajun Zhu, Dawei Lu, Yong Wang, Hongqi Fan.<br />
  "Unaligned RGBT UAV-Anti-UAV Tracking: A Benchmark." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2612.44408)] 
  [[code](https://github.com/983632847/Awesome-Multimodal-Object-Tracking)]

- **SepTracker:** Fei Feng, Xiangbo Shu, Binqian Xu, Boyang Li, Weidong Sheng, Kehua Guo, Yimian Dai.<br />
  "Infrared Small Target Tracking under Arbitrary One-to-Many Separation." TGRS (2026).
  [[paper](https://arxiv.org/abs/2612.42811)] 
  [[code](https://github.com/feifeng3989/SepTracker)]

- **WaveTrack:** Zhang, Jianming and Long, Jun and Liu, Yonghang and Yu, Lunfu and Wang, Lei.<br />
  "WaveTrack: Wave-Inspired Dynamic Coupling for RGBT Tracking." SPL (2026).
  [[paper](https://doi.org/10.1109/LSP.2026.3765418)]
  
- **TSDA-Track:** Fereshteh Aghaee Meibodi, Amir Mehdi Soufi Enayati, Shadi Alijani, Homayoun Najjaran.<br />
  "TSDA-Track: Template-Search Domain Adaptation via Feature Alignment for Cross-Modal Object Tracking." WACV (2026).
  [[paper](https://arxiv.org/abs/2609.38637)]
  
- **CoastWM:** Hongrui Liang, Yunfeng Yan.<br />
  "CoastWM: Cross-Modal Outage-Aware Spatiotemporal World Model for Visible-Thermal Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2612.39117)] 
  [[code](https://liang208263769-bit.github.io/CoastWM)]
  
- **DNSA:** Shenghui Huang and Shaomin Tang and Xinyi Li and Xu Qin and Binyuan Guo and Yuqi Wang and Ke Chen and Yuxin Deng and Qingyao Wu.<br />
  "Dual Non-Stationarity-Aware Test-Time Fusion Adaptation for RGB-T Tracking." Information Fusion (2026).
  [[paper](https://www.sciencedirect.com/science/article/pii/S1566253526009619)]
  
- **STPTrack:** Lan, Wangming and Jin, Xin and Zhou, Wei and Zhang, Chen and Song, Bingbing and Jiang, Qian.<br />
  "STPTrack: Semantic–Thermal Prior-Guided Tracking for Tiny UAVs in Long-distance Infrared Scenes." TGRS (2026).
  [[paper](https://doi.org/10.1109/TGRS.2026.3764528)] 
  [[code](https://github.com/jinxinhuo/STPTrack)]
  
- **CGA:** Binxin Luo, Haorui Zuo, Meihui Li, Naveed Akhtar.<br />
  "Conditional Generative Alignment for Non-Aligned RGB-T Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2612.26086)]
  
- **UAVTrack-110k:** Menghao Hu, Shanheng Liu, Haowei Sun, Yufeng Wang, Shenghui Huang, Xiaoshan Yang, Ke Chen, Changsheng Xu, Ke Lu, Yaowei Wang.<br />
  "UAVTrack-110k: A Benchmark and Alignment-Tolerant Framework for Misaligned RGB-T Anti-UAV Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2612.20001)] 
  [[code](XXXXXXXXXXXXXXXXXXXXXX)]

- **MSTrack:** Jin Shi, et al.<br />
  "MSTrack: Multi-Modal Feature Aggregation and Spatio-Temporal Memory Context Encoding for Ground and UAV RGB-Thermal Infrared Tracking." Remote Sensing (2026).
  [[paper](https://doi.org/10.3390/rs18224004)]

    
- **FADA:** Jianming Zhang, Yonghang Liu, Jun Long, Yiting Yang.<br />
  "Frequency-Aware Dynamic Aggregation for Robust RGBT Tracking." ArXiv (2026).
  [[paper](https://openaccess.thecvf.com/content/ACCV2026/html/Zhang_Frequency-Aware_Dynamic_Aggregation_for_Robust_RGBT_Tracking_ACCV_2026_paper.html)] 
  [[code](https://github.com/Yh-cs/FADA)]
    
- **RCEF:** Jinpeng Xu, Yingguang Hao, Hongyu Wang.<br />
  "Reliability-to-relevance reasoning for RGB-T tracking." IWACCE (2026).
  [[paper](https://doi.org/10.1117/12.3137713)]
  
- **TSAT:** Yun Xiao, Hailong Ye, Zhicheng Zhao, Lei Liu, Amir Hussain.<br />
  "Test-Time Selective Adaptation for Cross-Modal UAV Object Tracking with Token Shift." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2611.15059)]
  
- **GateKVT:** Jinxia Xie, Jianjun Qian, Liangtao Shi, Lei Luo, Jian Yang.<br />
  "Gated KV-Cache-Based Progressive Fusion for RGB-T Tracking." ACM MM (2026).
  [[paper](https://doi.org/10.1145/3767308.3835287)] 

- **U2Track:** Qionglin Ren, Dawei Zhang, Chunxu Tian, Dan Zhang.<br />
  "Object-Centric Alignment and Deformable Fusion for Unaligned RGBT Anti-UAV Tracking." ACM MM (2026).
  [[paper](https://dl.acm.org/doi/10.1145/3767308.3835490)]
  
- **WTTrack:** Tao Han and Shan Jin and Dawei Zhang and Qiaoqin Zhu and Xiaowei He and Zhonglong Zheng and Jun Zhang.<br />
  "Learning frequency domain feature fusion for robust RGBT tracking." Signal Processing: Image Communication (2026).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S0923596526002778)] 
  [[code](https://github.com/HanTal0814/WTTrack)]


- Yang, Congxian and Wang, Dong and Zhang, Lijuan.<br />
  "Dual-Stream Attention and Complementarity Fusion RGB-T Tracking Based on Siamese Network." IEEE Access (2026).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11754970)]
  
- **FETA:** Shiguo Chen, Linzhi Xu, Xiangyang Li, Chunna Tian.<br />
  "Frequency-space enhanced and temporal adaptative RGBT object tracking." Neurocomputing (2026).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S0925231225009129)]
  
- **RAGM-track:** Bo Yuan, Yaoru Sun, Hongyu Sun.<br />
  "RAGM-track: Typed graph memory for reliability-conditioned identity reasoning in RGB-T multi-object tracking." Information Sciences (2026).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S002002552601220X)]
  
- **LMFTrack:** Xiang Liu and Haiyan Li and Xiangxian Li and Jinde Cao and Shidong Xie and Jie Cai.<br />
  "Semantic language-guided multi-modal context-scale aware and sparse fusion for RGB-t tracking." Information Sciences (2026).
  [[paper](https://www.sciencedirect.com/science/article/pii/S0020025526012314)]
  
- **ThermalTrack:**  Yiming Yang, Jeremy P. Bos.<br />
  "Tracking the Invisible: Self-Supervised Wheel Track Detection with Thermal-RGB Fusion ."  IROS (2026).
  [[paper](https://arxiv.org/abs/2610.13872)] 
  [[code](https://digitalcommons.mtu.edu/thermaltrack/)]
  
- **GAP-Track:** Shiyu Zhang, Tianyang Xu, Zhangyong Tang, He Wang, Xiao-Jun Wu & Josef Kittler.<br />
  "GAP-Track: Bridging the Resolution Gap for Cross-Resolution RGBT Tracking." ECCV (2026).
  [[paper](https://link.springer.com/chapter/10.1007/978-3-032-37189-8_4)] 
  [[code](https://github.com/shijiahahaha/GAPTrack)]
  
- **ESMTrack:** Shenglan Li, Rui Yao, Kunyang Sun, Hong Jia, Yong Zhou, Javen Qinfeng Shi, Xinyu Zhang.<br />
  "End-to-End Self-Supervised RGB-T Tracking without Modality Misleading." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2609.37162)] 
  [[code](https://github.com/LiShenglana/ESMTrack)]
  
- **DSRTrack:** Jingjing Li, Hanlin Qin, Yue Yu, Shuai Yuan, Xupei Zhang, Juliu Li, Steven Landgraf.<br />
"DSRTrack: Disturbance-Aware State Recovery and Volatility Regulation for RGB-T Tracking." Information Fusion(2026).
[[paper](https://www.sciencedirect.com/science/article/abs/pii/S1566253526006792)]
[[code](https://github.com/qixi-alt/DSRTrack)]
[2026.09]

- **CoManTrack:** Yujia Dong and Haiyan Li and Yajie Liu and Xun Lang and Pengfei Yu and Hao Zhou.<br />
  "CoManTrack: Conflict-aware and manifold-adaptive RGBT tracking." Neural Networks (2026).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S0893608026010956)]
  
- **LGCTrack:** Yueying Zhang, Timing Li, Bing Cao & Pengfei Zhu .<br />
  "Local-to-Global Cross-Modal Coordination for Self-supervised RGB-T Tracking." ECCV (2026).
  [[paper](https://link.springer.com/chapter/10.1007/978-3-032-37627-5_19)] 
  [[code](https://github.com/zyyyya/LGCTrack)]

- **OCTA-SOT:** Xiaokang Liu, Qi Jia, Jinrui Wang, Chengzhou Li, Yu Liu & Weimin Wang .<br />
  "OCTA-SOT: Online Cross-modal Trajectory Adjustment for RGBT Anti-UAV Single Object Tracking Under Spatio-Temporal Misalignment." ECCV (2026).
  [[paper](https://link.springer.com/chapter/10.1007/978-3-032-37335-9_17)] 
  [[code](https://github.com/xkliu-eps/AntiUAV_RGBT_Tracking/)]

- **MGAFTracker:** Aihua Liu · Wenxu Liu · Songjiang Feng · Tao Wu · Qiaona Zheng.<br />
  "RGB-T object tracking method based on multi-granularity adaptive fusion." ArXiv (2026).
  [[paper](https://www.nature.com/articles/s41598-026-67207-4_reference.pdf)]   
- **AALTrack:** Huang, Lili and Yan, Chengzhi and Jin, Jiandong and Liu, Lei and Li, Chenglong.<br />
  "Efficient RGBT Tracking via Alternating Attention Learning." TCSVT (2026).
  [[paper](https://doi.org/10.1109/TCSVT.2026.3730605)]
  
- **SACATrack:** Li, Ning and Zhong, Bineng and Liang, Qihua and Wei, Bo and Pan, Jie and Song, Shuxiang.<br />
  "SACATrack: Joint Scale-aware and Context-aware for Robust RGB-T Tracking." TMM (2026).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11672823)] 
  [[code](https://github.com/mywebinfo65536/SACATrack)]
  
- **DS4Net:** Jie Hu, Yuanhao Zheng, Sixian Chan.<br />
  "Dual-Stream Self-Supervised Synergistic Network for Robust RGB-T Fusion and Tracking." ACM Transactions on Intelligent Systems and Technology (2026).
  [[paper](https://dl.acm.org/doi/10.1145/3821537)]
  
- **HAT:** Wang, He.<br />
  "Efficient Hybrid Adapter for Visible-Thermal Tracking." ICIP (2026).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11630165)]
  
- **IWA:** Zhang, Shiyu and Xu, Tianyang and Tang, Zhangyong and Wu, Xiao-Jun and Kittler, Josef.<br />
  "Focusing on What Matters: Importance Weighted Attention for RGB-T Tracking." TCSVT (2026).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11658928)]
  
- **DTTrack:** Zhijiang Dai and Jiatian Mei and Mengjin Xiao and Jianhou Gan and Wenqi Ren and Juxiang Zhou.<br />
  "DTTrack: A twin-signal progressive feedback network for RGB-T tracking." PR (2026).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S0031320326015669)]
  
- **PTPTrack:** Zhang, Dawei and Xu, Dongsheng and Yang, Chengzhuan and Wang, Xiao and Zheng, Zhonglong and Wang, Hua and Zhang, Jun.<br />
  "PTPTrack: Progressive Temporal Prompting for Thermal Infrared Tracking." TCSVT (2026).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11653456)] 
  [[code](https://github.com/xds-zjnu/PTPTrack)]
  
- **FTTrack:** Yutong Gu; Xin Zhou; Zichun Zhou; Hongwen Yu; Junjie Zhang.<br />
  "FTTrack: RGB-T Tracking with Frequency-Adaptive Fusion and Temporal Enhancement." SPL (2026).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11643798)]
  
- **GPTrack:** Li, Jingjing and Qin, Hanlin and Yu, Yue and Zhang, Xupei and Li, Juliu.<br />
  "GPTrack: Graph-Topological Priors and Physics-Aware Interaction for RGB-T Tracking." TCSVT (2026).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11638211)] 
  [[code](https://github.com/qixi-alt/GPTrack)]
  
- **FITrack:** Li, Yunzhen and Zhong, Bineng and Liang, Qihua and Zheng, Yaozong and Li, Ning and Song, Shuxiang.<br />
  "Frequency-guided and Temporal Prompt Information Integration for RGB-T Tracking." TCSVT (2026).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11631736)]
  
- **TA-HyperNet:** Zhaoding Ding, Chenglong Li, Jiandong Jin, Kewei Ying, Wentao Wu.<br />
  "Parameter-Dynamic Adaptive Fusion and Calibration Network for RGBT Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2608.01807)]
  
- **DRGBT-1K:** Zhaodong Ding, Chenglong Li, Zeyu Ding, Futian Wang, Jin Tang.<br />
  "DRGBT-1K: A Large-scale High-quality Benchmark for Dynamic RGBT Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2607.19772)] 
  [[dataset](https://github.com/zhaodongAH/DRGBT-1K)]
  
- **CM-UOT & SARLA:** Yun Xiao, Zhihong Hong, Jiandong Jin, Chenglong Li, Jin Tang, Amir Hussain.<br />
  "Cross-Modal UAV Object Tracking: State-Aware Representation Learning and A Unified Benchmark." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2607.18768)] 
  [[code](ttps://github.com/hongsmile365/sarla-)]
  
- **CMPTrack:** Xinyang Xie, Yun Gao, Ading Jin.<br />
  "CMPTrack: Four-branch RGBT tracker based on cross Mamba prompt." DSP (2026).
  [[paper](https://www.sciencedirect.com/science/article/pii/S1051200426005117)]
  
- **PMFNet:** Jie Cao, Xue Feng, Haopeng Liang, Xiaoyang Shi & Shanqin Yuan.<br />
  "PMFNet: collaborative prompt enhancement and dynamic fusion for robust RGB-thermal tracking." The Visual Computer (2026).
  [[paper](https://link.springer.com/article/10.1007/s00371-026-04520-z)] 
  [[code](https://github.com/limomo-xuehua/PMFNet)]

- **TPF:** Lu, Andong and Guo, Yuanzhi and Wang, Kunpeng and Li, Chenglong and Tang, Jin and Luo, Bin.<br />
  "Pixel-Level RGBT Fusion Tracking via Heterogeneous Multi-Expert Distillation and Decoupled Representation Learning." TIP (2026).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11574556)]
  
- **TCTracker:** Chunmao Li, Weidai Xia, Fang Liu.<br />
  "TCTracker: A RGB-T Tracking via Text-Guided and Contrast-Learning Enhancement." ArXiv (2026).
  [[paper](https://www.researchsquare.com/article/rs-9939783/v1)]
  
- **HRPG:** Zhou, Yun and Wang, Weijie and Tan, Chunyu and Hong, Richang.<br />
  "HRPG: Hierarchical Relational Propagation and Guidance for Robust RGBT Tracking." TMM (2026).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11553422)]
  
- **TFTrack:** Yuan, Di and Zhang, Haiping and Li, Xuyang and Liu, Qiao and He, Zhenyu.<br />
  "Temporal Information and Feature Fusion for RGBT Tracking." IEEE Sensors Journal (2026).
  [[paper](https://ieeexplore.ieee.org/document/11547855)] 

- **GTUTrack:** Liu, Lei, Qi Li, Jiaxin Lv, and Jiaxiang Wang.<br />
  "Search Region-Guided Adaptive Template Update for Robust Multi-Modal UAV Tracking." Remote Sensing (2026).
  [[paper](https://www.mdpi.com/2072-4292/18/11/1817)]
  
- Qilong Li, Yueping Peng, Wenchao Kang, Wei Tang & Xuekai Zhang.<br />
  "RGBT Tracking via Spatial Prior Feature Extraction for Attention." ICFEICT (2026).
  [[paper](https://link.springer.com/chapter/10.1007/978-981-95-8660-8_16)]
  
- **MMRGBT:** Andong Lu, Zhaodong Ding, Chenglong Li, Jin Tang, Zongwei Wu, Yuedong Tan, Radu Timofte, Xiantao Hu, He Wang, Zhangyong Tang, Tianyang Xu, Xiaojun Wu, Ying Tai, Jian Yang, Yabin Zhu, Chunhui Zhang, Li Liu, Hao Wen, Xi Zhou, Yanfeng Wang, Shilei Wang, Yipin Du, Yongkang Cheng, Pujian Lai, Dong Gao, Gong Cheng, Jihuan Xi, Yong Zhou, Jinglin Zhou, Xuefeng Zhu.<br />
  "Object Tracking in the Real World: URVIS 2026 Study and Benchmark." ArXiv (2026).
  [[paper](https://openaccess.thecvf.com/content/CVPR2026W/URVIS/papers/Lu_Object_Tracking_in_the_Real_World_URVIS_2026_Study_and_CVPRW_2026_paper.pdf)] 
  [[project](https://urvis-workshop.github.io/)] 
  [[code](https://github.com/Multi-Modality-Tracking/URVIS-2026-ObjectTracking-MMRGBT.git)]
  
- **MOSSTrack:** Yisong Liu, He Yao, Junlong Cheng, Yujie Lu, Junqi Bai, Min Zhu.<br />
  "MOSSTrack: Modality-Specific Spatio-Temporal Context Learning for RGB-T Tracking." CVPR Findings (2026).
  [[paper](https://github.com/lyssyl157/MoSSTrack)] 
  [[code](https://github.com/lyssyl157/MOSSTrack)]
  
- **DCTrack:** Shilei Wang, et al.<br />
  "DCTrack: Divide-and-Conquer for Modality-Missing RGBT Tracking." CVPR Workshops (2026).
[[paper](https://openaccess.thecvf.com/content/CVPR2026W/URVIS/papers/Wang_DCTrack_Divide-and-Conquer_for_Modality-Missing_RGBT_Tracking_CVPRW_2026_paper.pdf)] 

- **UATrack:** Zhaodong Ding, Chenglong Li, Futian Wang & Jin Tang .<br />
  "Uncertainty-Aware RGBT Tracking." IJCV (2026).
  [[paper](https://link.springer.com/article/10.1007/s11263-026-02878-0)] 
  [[code](https://github.com/dongdong2061/UATrack)]
  
- **PMATrack:** Jiandong Jin ⋅ Chenglong Li ⋅ Hao Feng ⋅ Andong Lu ⋅ Lili Huang ⋅ Jin Tang.<br />
  "Progressive Multi-cue Alignment for Unaligned RGBT Tracking." CVPR (2026).
  [[paper](https://cvpr.thecvf.com/virtual/2026/poster/38417)]
  
- **SCDT:** Andong Lu ⋅ Ziyi Zha ⋅ Jiandong Jin ⋅ Shihao Li ⋅ Chenglong Li ⋅ Jin Tang ⋅ Bin Luo.<br />
  "Spatio-Temporal Conditional Denoising Transformer for Modality-Missing RGBT Tracking." CVPR (2026).
  [[paper](https://cvpr.thecvf.com/virtual/2026/poster/38117)] 
  [[code](XXXXXXXXXXXXXXXXXXXXXX)]
  
- Tian Ding ⋅ Hongtao Yang ⋅ Liangtao Shi ⋅ Jun Li ⋅ Xiantao Hu ⋅ Jian Yang ⋅ Ying Tai.<br />
  "Adaptive Depth Lightweight RGB-T Tracking with Holistic Token Routing." CVPR (2026).
  [[paper](https://cvpr.thecvf.com/virtual/2026/poster/39098)] 
  [[code](XXXXXXXXXXXXXXXXXXXXXX)]

- **CAT:** Anqi Bian, et al.<br />
  "CAT: Cross-Attention Adapter Transformer for RGB-Thermal Object Tracking." ArXiv (2026).
  [[paper](https://fyust.edu.cn/gjhyqk/cscwd2026/papers/paper_617.pdf)]
  
- **TAPTrack:** Cui, Xiaolong and Li, Xingxiu and Wu, Panlong and Liu, Xinan and He, Shan.<br />
  "TAPTrack: An Efficient Temporal-Aware Prompt Tracker for Infrared Anti-UAV Tracking." TGRS (2026).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11477854)] 
  [[code](https://github.com/cui344119693/TAPTrack)]
  
- **DRGBT:** Ding, Zhaodong and Li, Chenglong and Miao, Shengqing and Tang, Jin.<br />
  "Causality-Based Modality- and Platform-Invariant Representation Learning for Dynamic RGBT Tracking and a Benchmark." TIP (2026).
  [[paper](https://ieeexplore.ieee.org/document/11449406)] 
  [[code](https://github.com/dongdong2061/DRGBT)]
  
- **HATrack:** Shengbo Wang and Yunfeng Li and Lei Deng and Guangkai Sun and Mingli Dong and Lianqing Zhu.<br />
  "HATrack: Cross-modal Fusion RGBT Tracking with Heterogeneous Adapter." ESWA (2026).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S0957417426013394)] 
  [[code](https://github.com/wwwshengbo/HATrack)]
  
- **MIFMNet:** Runze Guo and Xiaoyong Sun and Bei Sun and Hanxiang Qian and Zhaoyang Dang and Peida Zhou and Feiyang Liu and Shaojing Su.<br />
  "MIFMNet: A Multimodal Interactions and Fusion Mamba for RGBT Tracking with UAV Platforms." Remote Sensing (2026).
  [[paper](https://api.semanticscholar.org/CorpusID:286996758)]
  
- **CoReTrack:** Yujia Dong, et al.<br />
  "CoReTrack: Consensus-residual fusion for reliability-aware RGBT tracking." ESWA (2026).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S0957417426009942)]
  
- **CAST:** Xiantao Hu and Fansheng Zeng and Bineng Zhong and Zhangyong Tang and Wenxuan Fang and Jun Li and Ying Tai and Jian Yang.<br />
  "Curriculum Adaptation for One-Stream RGB–T Tracking." PR (2026).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S0031320326004607)]
  
- **RAGTrack:** Hao Li, Yuhao Wang, Wenning Hao, Pingping Zhang, Dong Wang, Huchuan Lu.<br />
  "RAGTrack: Language-aware RGBT Tracking with Retrieval-Augmented Generation." CVPR (2026).
  [[paper](https://arxiv.org/abs/2603.03617)] 
  [[code](https://github.com/IdolLab/RAGTrack)]
  
- Wang, Xu and Zheng, Huanxin and Liao, Haohong and Zhang, Qiudan and Ma, Lin and Jiang, Jianmin.<br />
  "A Visual-Linguistic Approach for Robust RGB-Thermal Tracking with Dynamic Template Adaptation." TMM (2026).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11417308)] 

- **MSD:** Awad, Mohamed and Elliethy, Ahmed and Ahmad, M. Omair and Swamy, M.N.S.<br />
  "A Multi-level Self-Distillation-Based Unified Tracker for Efficient RGB-T Tracking." TIP (2026).
  [[paper](https://ieeexplore.ieee.org/document/11415354)] 
 

- **VCT:** Deng, Jiaqi and Chen, Si and Wang, Da-Han and Zhang, Xu-Yao and Yan, Yan.<br />
  "Video-Level Cross-Modal Temporal-Navigation for RGBT Tracking." TMM (2026).
  [[paper](https://ieeexplore.ieee.org/document/11417207)] 
 

- **CMCLTrack:** Li, Pengfei, Xiaohe Li, and Zide Fan.<br />
  "CMCLTrack: Reliability-Modulated Cross-Modal Adapter and Cross-Layer Mamba Fusion for RGB-T Tracking." Electronics  (2026).
  [[paper](https://www.mdpi.com/2079-9292/15/5/989)]
  
- **DDAT:** Liu, Qiao and Li, Qiao and Li, Xin and Pi, Jiatian and Yuan, Di and Liu, Yunpeng.<br />
  "Unsupervised Domain Adaptive Thermal Infrared Tracking." TMM (2026).
  [[paper](https://ieeexplore.ieee.org/document/11417270)] 
  [[code](https://github.com/QiaoLiuHit/DDAT)]
  
- **ACMI:** Xiao, Zile and Zhao, Yuhan and Ning, Chuanzhi and Hu, Yaocong and Tian, Jing and Liu, Bingyou.<br />
  "Adaptable Cross-Modality Interactive RGB-T Tracking for Extreme Scenarios." IEEE Sensors Journal (2026).
  [[paper](https://ieeexplore.ieee.org/document/11410036)] 
  
- **TCM-tracking:** Y Zhao, Y Wu, K Cao, D Zhang, B Liu, G Wan.<br />
  "TCM-tracking: Real-time cross-modal interactive RGBT tracking based on temporal correlation." IVC (2026).
  [[paper](https://www.sciencedirect.com/science/article/pii/S0262885626000491)] 
  [[code](https://github.com/yunqi831017/TCM-Tracking-Real-Time-Cross-Modal-Interactive-RGBT-Tracking-Based-on-Temporal-Correlation)]
  
- **PromptTrack:** Li, Hangfei and Liu, Guangbin and Guo, Xiao and Zha, Yufei and Zhang, Peng.<br />
  "PromptTrack: Streaming Spatial-Temporal Prompt Learning for RGB-T Tracking." TMM (2026).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11397188)]
  
- Wei Wei, et al.<br />
  "Category Text-Guided RGBT Tracking with Shared-Specific Feature Representation." Pattern Recognition (2026).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S0031320326002761)] 

- Liu, Jun and Ke, Wei and Sheng, Hao.<br />
  "Robust RGB-T Tracking via Multi-Feature Response Adaptive Fusion and Dynamic Selection Recovery." TCSVT (2026).
  [[paper](https://ieeexplore.ieee.org/document/11112641)]
  
- **STIFormer:** Boyue Xu, Yaqun Fang, Ruichao Hou, Tongwei Ren.<br />
  "STIFormer: RGB-T tracking via Spatial–Temporal Interaction Transformer." IVC (2026).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S0262885626000351)] 
  [[code](https://github.com/xuboyue1999/STIFormer)]

- Dae-Hyeon Park, et al.<br />
  "Gated side adapters with memory-efficient fine tuning for RGB-T tracking." ICT Express (2026).
  [[paper](https://www.sciencedirect.com/science/article/pii/S2405959526000226)]
  
- **TPMRI:** He Li, Jia Liang, Weihang Kong, Xingchen Zhang.<br />
  "Three-stage progressive modality reweighting and interaction framework for robust RGB-T tracking." KBS (2026).
  [[paper](https://www.sciencedirect.com/science/article/pii/S0950705126001966)]
  
- **ProMoT:** Chen, Jia and Xu, Rui and Chen, Si and Niu, Yuzhen and Yan, Yan and Wang, Da-Han.<br />
  "ProMoT: Progressive Prompting of Modality and Temporal Dynamics for RGB-T Tracking." TCSVT (2026).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11363450)]
  
- **SiamCCA:** Xing Hong et al.<br />
  "An Efficient Siamese Triple-Stream Network with Collaborative Channel-Spatial Aggregation for RGBT Tracking." Results in Engineering (2026).
  [[paper](https://www.sciencedirect.com/science/article/pii/S2590123026001568)] 
  [[code](https://github.com/Mrxing-abc/SiamCCA/tree/master)]
  
- **CAMT:** Yisong Xiao and Guixi Liu and Hanlin Huang and Ruke Xiong and Yinghao Li and Qian Lu and Zhiyu Wu.<br />
  "CAMT: A novel symmetric cross-modal adaptive modulation framework for RGB-T tracking." Neurocomputing (2026).
  [[paper](https://www.sciencedirect.com/science/article/pii/S0925231225032746)]
  
- **SFCATrack:** Yun Xiao; Yuhang Wang; Jiandong Jin; Wankang Zhang;Chenglong Li.<br />
  "Unaligned UAV RGBT Tracking: A Largescale Benchmark and a Novel Approach." AAAI (2026).
  [[paper](https://github.com/NOP1224/Unaligned_RGBT_Tracking/blob/main/Unaligned_UAV_RGBT_Tracking__A_Largescale_Benchmark_and_A_Novel_Approach_AAAI_CRC.pdf)] 
  [[code](https://github.com/Yhw-lol127/SFCATrack)]
  [[project](https://github.com/NOP1224/Unaligned_RGBT_Tracking)]

- **GOLA:** Zekai Shao, Yufan Hu, Jingyuan Liu, Bin Fan, Hongmin Liu.<br />
  "Group Orthogonal Low-Rank Adaptation for RGB-T Tracking." AAAI (2026).
  [[paper](https://arxiv.org/html/2512.05359v1)] 
  [[code](https://github.com/MelanTech/GOLA/blob/main/)]
  
- **CADTrack:** Hao Li; Yuhao Wang; Xiantao Hu; Wenning Hao;Pingping Zhang; Dong Wang; Huchuan Lu.<br />
  "CADTrack: Learning Contextual Aggregation with Deformable Alignment for Robust RGBT Tracking." AAAI (2026).
  [[paper](https://arxiv.org/abs/2511.17967)] 
  [[code](https://github.com/IdolLab/CADTrack)]

- **MoKA-HP:** Zhixi Wu, Si Chen, Da-Han Wang, Shunzhi Zhu.<br />
  "MoKA-HP: Motion-aware KAdaptation with historical prompts for efficient and robust RGB-T tracking." Neurocomputing (2026).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S0925231225028358)]

- **SFPT** Jiahao Wang; Fang Liu; Hao Wang; Shuo Li; Xinyi Wang;Puhua Chen.<br />
  "Semantic Feature Purification for Adversarially-Aware RGB-T Tracking." AAAI (2026).
  [[paper](https://ojs.aaai.org/index.php/AAAI/article/view/37949)]

- **PATrack:** Shengbo Wang and Yunfeng Li and Lei Deng and Guangkai Sun and Mingli Dong.<br />
  "PATrack: Infrared–visible image dynamic fusion with prompts and adapters for target tracking." Optics & Laser Technology (2026).
  [[paper](https://www.sciencedirect.com/science/article/pii/S0030399225020651)] 
  [[code](https://github.com/wwwshengbo/PATrack)]
  
#### 2025
- **MV-RGBT & MoETrack:** Zhangyong Tang, Tianyang Xu, Zhenhua Feng, Xuefeng Zhu, He Wang, Pengcheng Shao, Chunyang Cheng, Xiao-Jun Wu, Muhammad Awais, Sara Atito, Josef Kittler.<br />
  "Revisiting RGBT Tracking Benchmarks from the Perspective of Modality Validity: A New Benchmark, Problem, and Method." TIP (2025).
  [[paper](https://arxiv.org/abs/2405.00168)] 
  [[code](https://github.com/Zhangyong-Tang/MoETrack)]
  
- **MambaVT:** Simiao Lai, Chang Liu, Jiawen Zhu, Ben Kang, Yang Liu, Dong Wang, Huchuan Lu.<br />
  "MambaVT: Spatio-Temporal Contextual Modeling for robust RGB-T Tracking." TCSVT (2025).
  [[paper](https://arxiv.org/abs/2408.07889)]
  
- **QSTNet:** Ding, Zhaodong and Li, Chenglong and Wang, Tao and Wang, Futian.<br />
  "Quality-Aware Spatio-Temporal Transformer Network for RGBT Tracking." TIP (2025).
  [[paper](https://ieeexplore.ieee.org/document/11270003)] 
  [[code](https://zhaodongah.github.io/QSTNet)]
  
- **CGATrack:** Yun Xiao and Qi Li and Lei Liu and Chenglong Li.<br />
  "Cross-modal Guiding Attention for RGBT Tracking." Information Fusion (2025).
  [[paper](https://www.sciencedirect.com/science/article/pii/S156625352501070X)]
  
- **SiamDFF:** Houzhang Fang, Chenxing Wu, Kun Bai, Tianqi Chen, Xiaolin Wang, Xiyang Liu, Yi Chang, Luxin Yan.<br />
  "Infrared UAV Target Tracking with Dynamic Feature Refinement and Global Contextual Attention Knowledge Distillation." TMM (2025).
  [[paper](https://arxiv.org/abs/2512.04581)]

- **UniRTL:** Lian Zhang and Lingxue Wang and Yuzhen Wu and Mingkun Chen and Dezhi Zheng and Liangcai Cao and Bangze Zeng and Yi Cai.<br />
  "UniRTL: A universal RGBT and low-light benchmark for object tracking." PR (2025).
  [[paper](https://www.sciencedirect.com/science/article/pii/S0031320324007350)] 
  [[code](https://github.com/Liamzh0331/Unismot)]

- **SwiTrack:** Boyue Xu, Ruichao Hou, Tongwei Ren, Dongming Zhou, Gangshan Wu, Jinde Cao.<br />
  "SwiTrack: Tri-State Switch for Cross-Modal Object Tracking." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2511.16227)] 
  [[code](https://github.com/xuboyue1999/mmtrack.git)]
  
- **VT2V:** Kaixiang Yan and Wenhua Qian and Cong Bi and Xue Wang.<br />
  "VT2V: a benchmark of object tracking with aerial & ground cooperation and multi-modal images." KBS (2025).
  [[paper](https://www.sciencedirect.com/science/article/pii/S0950705125019033)] 
  [[code](https://github.com/MrShardfish94/VT2V)]
  
- **MPANet:** Liu, Xiang and Li, Haiyan and Sheng, Victor and Ma, Yujun and Liang, Xiaoguo and Wang, Guanbo.<br />
  "Scale-Aware Attention and Multi-Modal Prompt Learning with Fusion Adapter for RGBT Tracking." TMM (2025).
  [[paper](https://ieeexplore.ieee.org/document/11207526)]
  
- **VFPTrack:** Hongtao Yang, Bineng Zhong, Qihua Liang, Zhiruo Zhu, Yaozong Zheng, Ning Li.<br />
  "Robust RGB-T Tracking via Learnable Visual Fourier Prompt Fine-tuning and Modality Fusion Prompt Generation." TMM (2025).
  [[paper](https://arxiv.org/abs/2509.19733)]
  
- **HMFF:** Na Li, Kai Huang, Zihang Wang, Yuquan Gan & Jinglu He .<br />
  "Hierarchical multi-modal feature fusion for RGBT tracking." Signal, Image and Video Processing (2025).
  [[paper](https://link.springer.com/article/10.1007/s11760-025-04672-w)] 
  [[code](https://github.com/TrackingR/HMFF.git.)]
  
- **MCINet:** Zhao Gao and Dongming Zhou and Zhiyong Wu and Yisong Liu and Qingqing Shan.<br />
  "MCINet: Multimodal Context-Aware Network for RGBT Tracking." KBS (2025).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S0950705125013826)] 
  [[code](https://github.com/ysqidong-dotcon/MCINet)]
  
- **ACAttack:** Xinyu Xiang, Qinglong Yan, Hao Zhang, Jiayi Ma.<br />
  "ACAttack: Adaptive Cross Attacking RGB-T Tracker via Multi-Modal Response Decoupling." CVPR (2025).
  [[paper](https://openaccess.thecvf.com/content/CVPR2025/html/Xiang_ACAttack_Adaptive_Cross_Attacking_RGB-T_Tracker_via_Multi-Modal_Response_Decoupling_CVPR_2025_paper.html)] 
  [[code](https://github.com/Xinyu-Xiang/ACAttack)]
  
- **Bayer-Thermal:** Augustin Borne, Christophe Hennequin, Stéphane Bazeille, Philippe De Faria, Franz Quint, Sébastien Changey, and Christophe Cudel.<br />
  "Multimodal object tracking using raw visible and thermal infrared data." SPIE (2025).
  [[paper](https://doi.org/10.1117/12.3079227)]
  
- **FMTrack:** Xue, Yuanliang and Jin, Guodong and Zhong, Bineng and Shen, Tao and Tan, Lining and Xue, Chaocan and Zheng, Yaozong.<br />
  "FMTrack: Frequency-aware Interaction and Multi-Expert Fusion for RGB-T Tracking." TCSVT (2025).
  [[paper](https://ieeexplore.ieee.org/document/11134499)] 
  [[code](https://github.com/xyl-507/FMTrack)]

- Ma, Shaoyang and Zhang, Kai and Yang, Yao and Liu, Qiyan and Chen, Gang.<br />
  "Vision-Inspired Transformer-Based Thermal Infrared Target Tracking Framework for Internet of Things." IEEE Internet of Things Journal (2025).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11142785)]

- **MTNet:** Ruichao Hou, Boyue Xu, Tongwei Ren, Gangshan Wu.<br />
  "MTNet: Learning modality-aware representation with transformer for RGBT tracking." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2508.17280)]

- **EHDA:** Qiao Li, Kanlun Tan, Qiao Liu, Di Yuan, Xin Li, Yunpeng Liu.<br />
  "Efficient Hierarchical Domain Adaptive Thermal Infrared Tracking." ICASSP (2025).
  [[paper](https://ieeexplore.ieee.org/abstract/document/10890354)]

- Hoang, Quynh T. X. and Duong, Soan T. M. and Bui, Ly and Tran, Duy Q..<br />
  "A Confidence-Based Sampling Strategy for Dense Temporal Token Learning in Thermal Infrared Object Tracking." ICIP (2025).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11084483)] 

- **HFDAE:** Awad, Mohamed and Elliethy, Ahmed and Ahmad, M. Omair and Swamy, M. N. S..<br />
  "Adaptive Hierarchical Feature Difference Auto-Encoder for Robust RGB-T Object Tracking." ICIP (2025).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11084657)] 
  [[code](https://github.com/mohamed-e-awad/HFDAE)]
  
- **RAMR:** Zhao Gao and Dongming Zhou and Yisong Liu and Qingqing Shan.<br />
  "RAMR: A Role-Adaptive Modality Recalibration Network for RGBT Tracking." Expert Systems with Applications (2025).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S0957417425029926)] 
  [[code](https://github.com/ysqidong-dotcon/RAMR)]

- Augustin Borne, Christophe Hennequin, Stéphane Bazeille, Philippe De Faria, Franz Quint, Sébastien Changey, and Christophe Cudel.<br />
  "Multimodal object tracking using raw visible and thermal infrared data." QCAV (2025).
  [[paper](https://doi.org/10.1117/12.3079227)]
  
- **MFJA:** Xue, Hu and Zhu, Hao and Ran, Zhidan and Tang, Xianlun and Qi, Guanqiu and Zhu, Zhiqin and Kuok, Sin-Chi and Leung, Henry.<br />
  "Feature Fusion and Enhancement for Lightweight Visible-Thermal Infrared Tracking via Multiple Adapters." TCSVT (2025).
  [[paper](https://ieeexplore.ieee.org/document/11112670)] 
  [[code](https://github.com/huxue/MFJA)]
  
- **CST Anti-UAV:** Bin Xie, Congxuan Zhang, Fagan Wang, Peng Liu, Feng Lu, Zhen Chen, Weiming Hu.<br />
  "CST Anti-UAV: A Thermal Infrared Benchmark for Tiny UAV Tracking in Complex Scenes." ICCVW (2025).
  [[paper](https://arxiv.org/abs/2507.23473)]
  
- **TIPTrack:** Kaixiang Yan, Wenhua Qian.<br />
  "TIPTrack: time-series information prompt network for RGBT tracking." ESWA (2025).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S0957417425027721)]
  
- **MAP:** Guyue Hu, Zhanghuan Wang, Chenglong Li, Duzhi Yuan, Bin He & Jin Tang .<br />
  "Missingness-aware prompting for modality-missing RGBT tracking." J. King Saud Univ. Comput. Inf. Sci (2025).
  [[paper](https://link.springer.com/article/10.1007/s44443-025-00142-y)] 
  [[code](https://github.com/mmic-lcl/Datasets-and-benchmark-code)]
  
- **MRTTrack:** Pujian Lai and Dong Gao and Shilei Wang and Gong Cheng.<br />
  "Mining Representative Tokens via Transformer-based Multi-modal Interaction for RGB-T Tracking." PR (2025).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S0031320325008234)] 
  [[code](https://github.com/gao5yy/MRTTrack)]
  
- Jianming Chen and Dingjian Li and Xiangjin Zeng and Yaman Jing and Zhenbo Ren and Jianglei Di and Yuwen Qin.<br />
  "Cross-modal information interaction of binocular predictive networks for RGBT tracking." Digital Signal Processing (2025).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S1051200425004956)] 
  [[code](https://github.com/JMChenl/RGBT-tracking.git)]
  
- **DIDPT:** Muyang Li; Xiwen Ren; Guangwen Luo; Haofei Zhang; Ruqian Hao; Juanxiu Liu.<br />
  "DIDPT:Dense Interaction Deep Prompt RGBT Tracking." IEEE Sensors Journal (2025).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11063681)]
  
- **LRPD:** Qing kuo Hu, Yichen Li, Wenbin Yu.<br />
  "Exploiting Multimodal Prompt Learning and Distillation for RGB-T Tracking." ICMR (2025).
  [[paper](https://dl.acm.org/doi/abs/10.1145/3731715.3733332)]
  
- **MCIT:** Yu Qin and Jianming Zhang and Shimeng Fan and Zikang Liu and Jin Wang.<br />
  "MCIT: Multi-level cross-modal interactive transformer for RGBT tracking." Neurocomputing (2025).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S0925231225014304)] 
  [[code](https://github.com/zjjqinyu/MCIT)]
  
- **mmMobileViT:** Mahdi Falaki, Maria A. Amer.<br />
  "Lightweight RGB-T Tracking with Mobile Vision Transformers." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2506.19154)]
  
- Hui Zhao, Lei Zhang.<br />
  "Dual-stream siamese network for RGB-T dual-modal fusion object tracking on UAV." The Journal of Supercomputing (2025).
  [[paper](https://link.springer.com/article/10.1007/s11227-025-07519-w)]
  
- **MGNet** Jianming Zhang and Jing Yang and Yu Qin and Zhu Xiao and Jin Wang.<br />
  "MGNet: RGBT tracking via cross-modality cross-region mutual guidance." Neural Networks (2025).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S0893608025005878)]
  
- **MGTrack:** Ma, Shaoyang and Yang, Yao and Zhang, Kai and Chen, Gang.<br />
  "Transformer-Based Memory Guided Thermal Infrared Target Tracking Framework for Traffic Assistance." TITS (2025).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11005508)]
  
- **STTrack:** Yuan, Di and Zhang, Haiping and Liu, Qiao and Chang, Xiaojun and He, Zhenyu.<br />
  "Transformer-based RGBT Tracking with Spatio-Temporal Information Fusion." IEEE Sensors Journal (2025).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11026807)]
  
- **ARMN:** Ma, Shaoyang and Yang, Yao and Zhang, Kai and Chen, Gang.<br />
  "Transformer-Based Memory Guided Thermal Infrared Target Tracking Framework for Traffic Assistance." TITS (2025).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11005508)]
  
- **SiamMLGR:** Peng Gao and Shi-Min Li and Fei Wang and Hamido Fujita and Hanan Aljuaid and Ru-Yue Yuan.<br />
  "Learning multi-level graph attentional representation for thermal infrared object tracking." Engineering Applications of Artificial Intelligence (2025).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S0952197625009571)]
  
- **GDSTrack:** Shenglan Li, Rui Yao, Yong Zhou, Hancheng Zhu, Kunyang Sun, Bing Liu, Zhiwen Shao, Jiaqi Zhao.<br />
  "Modality-Guided Dynamic Graph Fusion and Temporal Diffusion for Self-Supervised RGB-T Tracking." IJCAI (2025).
  [[paper](https://arxiv.org/abs/2505.03507)] 
  [[code](https://github.com/LiShenglana/GDSTrack)]

- **SMMT:** Shang Zhang, Huanbin Zhang, Dali Feng, Yujie Cui, Ruoyan Xiong, Cen He.<br />
  "SMMT: Siamese Motion Mamba with Self-attention for Thermal Infrared Target Tracking." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2505.04088)]
  
- **DMD:** Hu, Yufan and Shao, Zekai and Fan, Bin and Liu, Hongmin.<br />
  "Dual-level Modality De-biasing for RGB-T Tracking." TIP (2025).
  [[paper](https://ieeexplore.ieee.org/abstract/document/10975100)]
  
- **AETrack:** Zhu, Zhiruo and Zhong, Bineng and Liang, Qihua and Yang, Hongtao and Zheng, Yaozong and Li, Ning.<br />
  "Adaptive Expert Decision for RGB-T Tracking." TCSVT (2025).
  [[paper](https://ieeexplore.ieee.org/abstract/document/10973112)]
  
- **MFNet:** Fanghua Hong; Wanyu Wang; Andong Lu; Lei Liu; Qunjing Wang.<br />
  "Efficient RGBT Tracking via Multi-Path Mamba Fusion Network." SPL (2025).
  [[paper](https://ieeexplore.ieee.org/abstract/document/10971948)]
  
- **SMTT:** Shang Zhang, HuiPan Guan, XiaoBo Ding, Ruoyan Xiong, Yue Zhang.<br />
  "SMTT: Novel Structured Multi-task Tracking with Graph-Regularized Sparse Representation for Robust Thermal Infrared Target Tracking." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2504.14566)] 

- **STARS:** Shang Zhang, Xiaobo Ding, Huanbin Zhang, Ruoyan Xiong, Yue Zhang.<br />
  "STARS: Sparse Learning Correlation Filter with Spatio-temporal Regularization and Super-resolution Reconstruction for Thermal Infrared Target Tracking." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2504.14491)] 

- **RAMCT:** Shang Zhang, Yuke Hou, Guoqiang Gong, Ruoyan Xiong, Yue Zhang.<br />
  "RAMCT: Novel Region-adaptive Multi-channel Tracker with Iterative Tikhonov Regularization for Thermal Infrared Tracking." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2504.14278)] 

- **DCFG:** Ruoyan Xiong, Yuke Hou, Princess Retor Torboh, Hui He, Huanbin Zhang, Yue Zhang, Yanpin Wang, Huipan Guan, Shang Zhang.<br />
  "DCFG: Diverse Cross-Channel Fine-Grained Feature Learning and Progressive Fusion Siamese Tracker for Thermal Infrared Target Tracking." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2504.14311)]
  
- **FETA:** Shiguo Chen and Linzhi Xu and Xiangyang Li and Chunna Tian.<br />
  "Frequency-space enhanced and temporal adaptative RGBT object tracking." Neurocomputing (2025).
  [[paper](https://www.sciencedirect.com/science/article/pii/S0925231225009129)]
  
- **AINet:** Andong Lu, Wanyu Wang, Chenglong Li, Jin Tang, Bin Luo.<br />
  "RGBT Tracking via All-layer Multimodal Interactions with Progressive Fusion Mamba." AAAI (2025).
  [[paper](https://ojs.aaai.org/index.php/AAAI/article/view/32618)] 

- **CAFormer:** Yun Xiao, Jiacong Zhao, Andong Lu, Chenglong Li, Bing Yin, Yin Lin, Cong Liu.<br />
  "Cross-modulated Attention Transformer for RGBT Tracking." AAAI (2025).
  [[paper](https://ojs.aaai.org/index.php/AAAI/article/view/32938)] 
  [[code](https://github.com/opacity-black/CAFormer)]

- Wei Wang, Xuming Wang, Yanjie Pu, Pengfei Zhang, Yinglong Feng, and Wanlong Qi.<br />
  "An RGB-T multimodal information fusion visual object tracking algorithm based on correlation filtering." ICGIP(2025).
  [[paper](https://doi.org/10.1117/12.3095449)]

- **TVTracker:** Gao, Fang and Wu, Wenjie and Jin, Yan and Tang, Jingfeng and Zheng, Hanbo and Ma, Shengheng and Yu, Jun.<br />
  "TVTracker: Target-Adaptive Text-Guided Visual Fusion for Multi-Modal RGB-T Tracking." IEEE Internet of Things Journal (2025).
  [[paper](https://ieeexplore.ieee.org/abstract/document/10948521)]
  
- **TAAT:** Zhangyong Tang and Tianyang Xu and Xiao-Jun Wu and Josef Kittler.<br />
  "Temporal aggregation for real-time RGBT tracking via fast decision-level fusion." Pattern Recognition Letters (2025).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S0167865525001229)] 
  [[code](https://github.com/Zhangyong-Tang/TAAT)]
  
- **FFTR:** Liao, Donghai and Shu, Xiu and Li, Zhihui and Liu, Qiao and Yuan, Di and Chang, Xiaojun and He, Zhenyu.<br />
  "Fine-grained Feature and Template Reconstruction for TIR Object Tracking." TCSVT (2025).
  [[paper](https://ieeexplore.ieee.org/abstract/document/10946152)]
  
- **NOT-156:** Sun, Chen and Wang, Xinyu and Fan, Shenghua and Dai, Xiaobing and Wan, Yuting and Jiang, Xiao and Zhu, Zengliang and Zhong, Yanfei.<br />
  "NOT-156: Night Object Tracking using Low-light and Thermal Infrared: From Multi-modal Common-aperture Camera to Benchmark Datasets." TGRS (2025).
  [[paper](https://ieeexplore.ieee.org/abstract/document/10938642)] 
  [[code](http://rsidea.whu.edu.cn/NOT156_dataset.htm)]
  
- **SHT:** Gao, Zhao and Zhou, Dongming and Cao, Jinde and Liu, Yisong and Shan, Qingqing.<br />
"Enhanced RGBT Tracking Network With Semantic Generation and Historical Context." IEEE TIM (2025).
[[paper](https://ieeexplore.ieee.org/document/10925564)]

- **IAMTrack:** Huiwei Shi, Xiaodong Mu, Hao He, Chengliang Zhong, Bo Zhang & Peng Zhao.<br />
  "IAMTrack: interframe appearance and modality tokens propagation with temporal modeling for RGBT tracking." Applied Intelligence (2025).
  [[paper](https://scholar.google.com/scholar_url?url=https://link.springer.com/article/10.1007/s10489-025-06438-w&hl=zh-TW&sa=X&d=15595010303750605411&ei=zBTpZ4nRIKOh6rQPv_T2iAg&scisig=AFWwaeZl_r2bdQoySf260a4aPyWJ&oi=scholaralrt&hist=r_cpud8AAAAJ:10441837062453208129:AFWwaeY_qPHejjD8SbhwqiaY6sXf&html=&pos=0&folt=rel&fols=)] 

- **TPF:** Breaking Shallow Limits: Task-Driven Pixel Fusion for Gap-free RGBT Tracking.<br />
  "Breaking Shallow Limits: Task-Driven Pixel Fusion  for Gap-free RGBT Tracking." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2503.11247)] 

- **TUFNet:**  Yisong Liu, Zhao Gao, Yang Cao, Dongming Zhou.<br />
  " Two-stage Unidirectional Fusion Network for RGBT tracking." KBS (2025).
  [[paper](https://www.sciencedirect.com/science/article/pii/S0950705125000310)] 

- **MAT:** He Wang, Tianyang Xu, Zhangyong Tang, Xiao-Jun Wu, Josef Kittler.<br />
  "Multi-modal adapter for RGB-T tracking." Information Fusion (2025).
  [[paper](https://www.sciencedirect.com/science/article/pii/S1566253525000132)]
  [[code](https://github.com/ouha1998/MAT.git)]

- **BTMTrack:** Zhongxuan Zhang, Bi Zeng, Xinyu Ni, Yimin Du.<br />
  "BTMTrack: Robust RGB-T Tracking via Dual-template Bridging and Temporal-Modal Candidate Elimination." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2501.03616)] 


#### 2024
- **MMRGBT:** Lu, Andong and Li, Chenglong and Zhao, Jiacong and Tang, Jin and Luo, Bin.<br />
  "Modality-missing RGBT Tracking: Invertible Prompt Learning and High-quality Benchmarks." IJCV (2024).
  [[paper](https://link.springer.com/article/10.1007/s11263-024-02311-4)] 
  [[code](https://github.com/Alexadlu/Modality-missing-RGBT-Tracking)]
  
- **STMT:** Sun, Dengdi and Pan, Yajie and Lu, Andong and Li, Chenglong and Luo, Bin.<br />
  "Transformer RGBT Tracking With Spatio-Temporal Multimodal Tokens." TCSVT (2024).
  [[paper](https://ieeexplore.ieee.org/document/10589660)] 
  [[code](https://github.com/yinghaidada/STMT)]

- **TGTrack:** Chen, Liang and Zhong, Bineng and Liang, Qihua and Zheng, Yaozong and Mo, Zhiyi and Song, Shuxiang.<br />
  "Top-Down Cross-Modal Guidance for Robust RGB-T Tracking." TCSVT (2024).
  [[paper](https://ieeexplore.ieee.org/document/10614652)] 

- **MCTrack:** Hu, Xiantao and Zhong, Bineng and Liang, Qihua and Zhang, Shengping and Li, Ning and Li, Xianxian.<br />
  "Toward Modalities Correlation for RGB-T Tracking." TCSVT (2024).
  [[paper](https://ieeexplore.ieee.org/document/10517645)] 

- **LSAR:** Liu, Jun and Luo, Zhongqiang and Xiong, Xingzhong.<br />
  "Online Learning Samples and Adaptive Recovery for Robust RGB-T Tracking." TCSVT (2024).
  [[paper](https://ieeexplore.ieee.org/document/10159404)] 

- **SiamTFA:** Zhang, Jianming and Qin, Yu and Fan, Shimeng and Xiao, Zhu and Zhang, Jin.<br />
  "SiamTFA: Siamese Triple-Stream Feature Aggregation Network for Efficient RGBT Tracking." TITS (2024).
  [[paper](https://ieeexplore.ieee.org/abstract/document/10804856)] 
  [[code](https://github.com/zjjqinyu/SiamTFA)]

- **RFFM:** Zeng, D., Luo, H., Li, J., Gao, P.<br />
  "RGB-T Tracking via Region Filtering-Fusion and Prompt Learning." ICAUS (2024).
  [[paper](https://link.springer.com/chapter/10.1007/978-981-96-3552-8_15)]
  
- **DKDTrack:** Fanghua Hong, Mai Wen, Andong Lu, Qunjing Wang.<br />
  "DKDTrack: dual-granularity knowledge distillation for RGBT tracking." ICGIP (2024).
  [[paper](https://www.spiedigitallibrary.org/conference-proceedings-of-spie/13539/135392J/DKDTrack-dual-granularity-knowledge-distillation-for-RGBT-tracking/10.1117/12.3057742.short)] 

- Fanghua Hong, Jinhu Wang, Andong Lu, Qunjing Wang.<br />
  "Augmentative fusion network for robust RGBT tracking." ICGIP (2024).
  [[paper](https://www.spiedigitallibrary.org/conference-proceedings-of-spie/13539/135392I/Augmentative-fusion-network-for-robust-RGBT-tracking/10.1117/12.3057761.short)] 

- **CAFF:**  FENG Zihang, et al.<br />
  "A content-aware correlation filter with multi-feature fusion for RGB-T tracking." Journal of Systems Engineering and Electronics (2024).
  [[paper](https://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=10530492)]
  
- **DDFNe:** Chenglong Li, Tao Wang, Zhaodong Ding, Yun Xiao, Jin Tang.<br />
  "Dynamic Disentangled Fusion Network for RGBT Tracking." ArXiv (2024).
  [[paper](https://arxiv.org/abs/2412.08441)] 

- **TMTB:** Yimin Du, Bi Zeng, Qingmao Wei, Boquan Zhang & Huiting Hu.<br />
  "Transformer-Mamba-Based Trident-Branch RGB-T Tracker." PRICAI (2024).
  [[paper](https://link.springer.com/chapter/10.1007/978-981-96-0122-6_4)] 

- Shuixin Pan and Haopeng Wang and Dilong Li and Yueqiang Zhang and Bahubali Shiragapur and Xiaolin Liu and Qifeng Yu.<br />
  "A Lightweight Robust RGB-T Object Tracker Based on Jitter Factor and Associated Kalman Filter." Information Fusion (2024).
  [[paper](https://www.sciencedirect.com/science/article/pii/S1566253524006201)] 

- **SiamSCR:** Liu, Yisong and Zhou, Dongming and Cao, Jinde and Yan, Kaixiang and Geng, Lizhi.<br />
  "Specific and Collaborative Representations Siamese Network for RGBT Tracking." IEEE Sensors Journal (2024).
  [[paper](https://ieeexplore.ieee.org/document/10500316)] 

- Jianming Zhang, Jing Yang, Zikang Liu, Jin Wang.<br />
  "RGBT tracking via frequency-aware feature enhancement and unidirectional mixed attention." Neurocomputing (2024).
  [[paper](https://www.sciencedirect.com/science/article/pii/S0925231224016795)] 

- Jie Yu, Tianyang Xu, Xuefeng Zhu, Xiao-Jun Wu .<br />
  "Local Point Matching for Collaborative Image Registration and RGBT Anti-UAV Tracking." PRCV (2024).
  [[paper](https://link.springer.com/chapter/10.1007/978-981-97-8858-3_29)] 
  [[code](https://github.com/muqiu791/prcv)]

- **FHAT:** Lei Lei, Xianxian Li.<br />
  "RGB-T tracking with frequency hybrid awareness." Image and Vision Computing (2024).
  [[paper](https://www.sciencedirect.com/science/article/pii/S0262885624004359)] 

- **ACENet:** Zhengzheng Tu, Le Gu, Danying Lin, Zhicheng Zhao.<br />
  "ACENet: Adaptive Context Enhancement Network for RGB-T Video Object Detection." PRCV (2024).
  [[paper](https://link.springer.com/chapter/10.1007/978-981-97-8685-5_8)] 
  [[code](https://github.com/bscs12/ACENet)]

- **MMSTC:** Zhang, Tianlu and Jiao, Qiang and Zhang, Qiang and Han, Jungong.<br />
  "Exploring Multi-Modal Spatial–Temporal Contexts for High-Performance RGB-T Tracking." TIP (2024).
  [[paper](https://ieeexplore.ieee.org/document/10605602)] 

- **CKD:** Andong Lu, Jiacong Zhao, Chenglong Li, Yun Xiao, Bin Luo.<br />
  "Breaking Modality Gap in RGBT Tracking: Coupled Knowledge Distillation." ACM MM (2024).
  [[paper](https://arxiv.org/abs/2410.11586)] 
  [[code](https://github.com/Multi-Modality-Tracking/CKD)]

- **TBSI:** Li, Bo and Peng, Fengguang and Hui, Tianrui and Wei, Xiaoming and Wei, Xiaolin and Zhang, Lijun and Shi, Hang and Liu, Si.<br />
  "RGB-T Tracking with Template-Bridged Search Interaction and Target-Preserved Template Updating." TPAMI (2024).
  [[paper](https://ieeexplore.ieee.org/abstract/document/10706882)] 
  [[code](https://github.com/RyanHTR/TBSI)]

- **CFBT:** Zhirong Zeng, Xiaotao Liu, Meng Sun, Hongyu Wang, Jing Liu.<br />
  "Cross Fusion RGB-T Tracking with Bi-directional Adapter." ArXiv (2024).
  [[paper](https://arxiv.org/abs/2408.16979)] 

- **SiamSEA:** Zihan Zhuang, Mingfeng Yin, Qi Gao, Yong Lin, Xing Hong.<br />
  "SiamSEA: Semantic-aware Enhancement and Associative-attention Dual-Modal Siamese Network for Robust RGBT Tracking." IEEE Access (2024).
  [[paper](https://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=10634538)] 
  
- **VLCTrack:** Wang, Jiahao and Liu, Fang and Jiao, Licheng and Gao, Yingjia and Wang, Hao and Li, Shuo and Li, Lingling and Chen, Puhua and Liu, Xu.<br />
  "Visual and Language Collaborative Learning for RGBT Object Tracking." TCSVT (2024).
  [[paper](https://ieeexplore.ieee.org/abstract/document/10620225)] 

- **MATI:** Li, Kai, Lihua Cai, Guangjian He, and Xun Gong.<br />
  "MATI: Multimodal Adaptive Tracking Integrator for Robust Visual Object Tracking." Sensors (2024).
  [[paper](https://scholar.google.com/scholar_url?url=https://www.mdpi.com/1424-8220/24/15/4911&hl=zh-TW&sa=X&d=14839197097615148070&ei=BXusZp-aO4WDy9YPk62U2Ag&scisig=AFWwaeabTxc27aJsTqC6-Qs7Z4zo&oi=scholaralrt&hist=r_cpud8AAAAJ:10441837062453208129:AFWwaeY_qPHejjD8SbhwqiaY6sXf&html=&pos=0&folt=rel&fols=)] 

- **PDAT:** Qiao Li, Kanlun Tan, Qiao Liu, Di Yuan, Xin Li, Yunpeng Liu.<br />
  "Progressive Domain Adaptation for Thermal Infrared Object Tracking." ArXiv (2024).
  [[paper](https://arxiv.org/abs/2407.19430)] 

- **ReFocus:** Lai, Simiao and Liu, Chang and Wang, Dong and Lu, Huchuan.<br />
  "Refocus the Attention for Parameter-Efficient Thermal Infrared Object Tracking." TNNLS (2024).
  [[paper](https://ieeexplore.ieee.org/abstract/document/10601348)] 

- **MMSTC:** Zhang, Tianlu and Jiao, Qiang and Zhang, Qiang and Han, Jungong.<br />
  "Exploring Multi-modal Spatial-Temporal Contexts for High-performance RGB-T Tracking." TIP (2024).
  [[paper](https://ieeexplore.ieee.org/abstract/document/10605602)] 

- **MELT:** Zhangyong Tang, Tianyang Xu, Xiao-Jun Wu, and Josef Kittler.<br />
  "Multi-Level Fusion for Robust RGBT Tracking via Enhanced Thermal Representation." ACM TOMM (2024).
  [[paper](https://dl.acm.org/doi/abs/10.1145/3678176)] 
  [[code](https://github.com/Zhangyong-Tang/MELT)]

- **NLMTrack:** Miao Yan, Ping Zhang, Haofei Zhang, Ruqian Hao, Juanxiu Liu, Xiaoyang Wang, Lin Liu.<br />
  "Enhancing Thermal Infrared Tracking with Natural Language Modeling and Coordinate Sequence Generation." ArXiv (2024).
  [[paper](https://arxiv.org/abs/2407.08265)] 
  [[code](https://github.com/ELOESZHANG/NLMTrack)]

- Yang Luo, Xiqing Guo, Hao Li.<br />
  "From Two-Stream to One-Stream: Efficient RGB-T Tracking via Mutual Prompt Learning and Knowledge Distillation." ArXiv (2024).
  [[paper](https://arxiv.org/abs/2403.16834)] 

- Zhao, Qian, Jun Liu, Junjia Wang, and Xingzhong Xiong.<br />
  "Real-Time RGBT Target Tracking Based on Attention Mechanism." Electronics (2024).
  [[paper](https://www.mdpi.com/2079-9292/13/13/2517)] 

- **MIGTD:** Yujue Cai, Xiubao Sui, Guohua Gu, Qian Chen.<br />
  "Multi-modal interaction with token division strategy for RGB-T tracking." PR (2024).
  [[paper](https://www.sciencedirect.com/science/article/pii/S0031320324003777)] 

- **GMMT:** Zhangyong Tang, Tianyang Xu, Xuefeng Zhu, Xiao-Jun Wu, Josef Kittler.<br />
  "Generative-based Fusion Mechanism for Multi-Modal Tracking." AAAI (2024).
  [[paper](https://arxiv.org/abs/2309.01728)] 
  [[code](https://github.com/Zhangyong-Tang/GMMT)]

- **BAT:** Bing Cao, Junliang Guo, Pengfei Zhu, Qinghua Hu.<br />
  "Bi-directional Adapter for Multi-modal Tracking." AAAI (2024).
  [[paper](https://arxiv.org/abs/2312.10611)] 
  [[code](https://github.com/SparkTempest/BAT)]

- **TATrack:** Hongyu Wang, Xiaotao Liu, Yifan Li, Meng Sun, Dian Yuan, Jing Liu.<br />
  "Temporal Adaptive RGBT Tracking with Modality Prompt." AAAI (2024).
  [[paper](https://arxiv.org/abs/2401.01244)] 

- **ProFormer:** Yabin Zhu, Chenglong Li, Xiao Wang, Jin Tang, Zhixiang Huang.<br />
  "RGBT Tracking via Progressive Fusion Transformer with Dynamically Guided Learning." TCSVT (2024).
  [[paper](https://ieeexplore.ieee.org/document/10506555/)] 

- **QueryTrack:** Fan, Huijie and Yu, Zhencheng and Wang, Qiang and Fan, Baojie and Tang, Yandong.<br />
  "QueryTrack: Joint-Modality Query Fusion Network for RGBT Tracking." TIP (2024).
  [[paper](https://ieeexplore.ieee.org/document/10516307)] 

- **CAT++:** Liu, Lei and Li, Chenglong and Xiao, Yun and Ruan, Rui and Fan, Minghao.<br />
  "RGBT Tracking via Challenge-Based Appearance Disentanglement and Interaction." TIP (2024).
  [[paper](https://ieeexplore.ieee.org/abstract/document/10460420)] 

- **AMNet:** Zhang, Tianlu and He, Xiaoyi and Jiao, Qiang and Zhang, Qiang and Han, Jungong.<br />
  "AMNet: Learning to Align Multi-modality for RGB-T Tracking." TCSVT (2024).
  [[paper](https://ieeexplore.ieee.org/abstract/document/10472533)] 


- **AFter:** Andong Lu, Wanyu Wang, Chenglong Li, Jin Tang, Bin Luo.<br />
  "AFter: Attention-based Fusion Router for RGBT Tracking." ArXiv (2024).
  [[paper](https://arxiv.org/abs/2405.02717)] 
  [[code](https://github.com/Alexadlu/AFter)]

- **CSTNet:** Yunfeng Li, Bo Wang, Ye Li, Zhiwen Yu, Liang Wang.<br />
  "Transformer-based RGB-T Tracking with Channel and Spatial Feature Fusion." ArXiv (2024).
  [[paper](https://arxiv.org/abs/2405.03177)] 
  [[code](https://github.com/LiYunfengLYF/CSTNet)]

#### 2023
- **TBSI:** Hui, Tianrui and Xun, Zizheng and Peng, Fengguang and Huang, Junshi and Wei, Xiaoming and Wei, Xiaolin and Dai, Jiao and Han, Jizhong and Liu, Si.<br />
  "Bridging Search Region Interaction with Template for RGB-T Tracking." CVPR (2023).
  [[paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Hui_Bridging_Search_Region_Interaction_With_Template_for_RGB-T_Tracking_CVPR_2023_paper.pdf)] 
  [[code](https://github.com/RyanHTR/TBSI)]

- **CMD:** Zhang, Tianlu and Guo, Hongyuan and Jiao, Qiang and Zhang, Qiang and Han, Jungong.<br />
  "Efficient RGB-T Tracking via Cross-Modality Distillation." CVPR (2023).
  [[paper](https://ieeexplore.ieee.org/document/10205202)] 

- **DFNet:** Jingchao Peng , Haitao Zhao , and Zhengwei Hu.<br />
  "Dynamic Fusion Network for RGBT Tracking." TITS (2023).
  [[paper](https://arxiv.org/abs/2109.07662)] 
  [[code](https://github.com/PengJingchao/DFNet)]
  
- **DFAT:** Zhangyong Tang, Tianyang Xu, Hui Li, Xiao-Jun Wu, XueFeng Zhu, Josef Kittler.<br />
  "Exploring fusion strategies for accurate RGBT visual object tracking." Information Fusion (2023).
  [[paper](https://arxiv.org/abs/2201.08673)] 
  [[code](https://github.com/Zhangyong-Tang/DFAT)]

- **QAT:** Lei Liu, Chenglong Li, Yun Xiao, Jin Tang.<br />
  "Quality-Aware RGBT Tracking via Supervised Reliability Learning and Weighted Residual Guidance." ACM MM  (2023).
  [[paper](https://dl.acm.org/doi/10.1145/3581783.3612341)] 

- **GuideFuse:** Zhang, Zeyang and Li, Hui and Xu, Tianyang and Wu, Xiao-Jun and Fu, Yu.<br />
  "GuideFuse: A Novel Guided Auto-Encoder Fusion Network for Infrared and Visible Images." TIM (2023).
  [[paper](https://ieeexplore.ieee.org/document/10330731)] 

- Xingchen Zhang, Yiannis Demiris.<br />
  "Self-Supervised RGB-T Tracking with Cross-Input Consistency." ArXiv (2023).
  [[paper](https://arxiv.org/abs/2301.11274)]
  
- **MPLT:** Yang Luo, Xiqing Guo, Hui Feng, Lei Ao.<br />
  "RGB-T Tracking via Multi-Modal Mutual Prompt Learning." ArXiv (2023).
  [[paper](https://arxiv.org/abs/2308.16386)] 
  [[code](https://github.com/HusterYoung/MPLT)]

#### 2022
- **HMFT:** Pengyu Zhang, Jie Zhao, Dong Wang, Huchuan Lu, Xiang Ruan.<br />
  "Visible-Thermal UAV Tracking: A Large-Scale Benchmark and New Baseline." CVPR (2022).
  [[paper](https://arxiv.org/abs/2204.04120)] 
  [[code](https://github.com/zhang-pengyu/HMFT)]

- **MFGNet:** Xiao Wang, Xiujun Shu, Shiliang Zhang, Bo Jiang, Yaowei Wang, Yonghong Tian, Feng Wu.<br />
  "MFGNet: Dynamic Modality-Aware Filter Generation for RGB-T Tracking." TMM  (2022).
  [[paper](https://arxiv.org/abs/2107.10433)] 
  [[code](https://github.com/wangxiao5791509/MFG_RGBT_Tracking_PyTorch)]

- **MBAFNet:** Li, Yadong and Lai, Huicheng and Wang, Liejun and Jia, Zhenhong.<br />
  "Multibranch Adaptive Fusion Network for RGBT Tracking." IEEE Sensors Journal (2022).
  [[paper](https://ieeexplore.ieee.org/document/9721310)] 

- **AGMINet:** Mei, Jiatian and Liu, Yanyu and Wang, Changcheng and Zhou, Dongming and Nie, Rencan and Cao, Jinde.<br />
  "Asymmetric Global–Local Mutual Integration Network for RGBT Tracking." TIM (2022).
  [[paper](https://ieeexplore.ieee.org/abstract/document/9840392/)] 

- **APFNet:** Yun Xiao, Mengmeng Yang, Chenglong Li, Lei Liu, Jin Tang.<br />
  "Attribute-Based Progressive Fusion Network for RGBT Tracking." AAAI (2022).
  [[paper](https://cdn.aaai.org/ojs/20187/20187-13-24200-1-2-20220628.pdf)] 
  [[code](https://github.com/yangmengmeng1997/APFNet)]

- **DMCNet:** Lu, Andong and Qian, Cun and Li, Chenglong and Tang, Jin and Wang, Liang.<br />
  "Duality-Gated Mutual Condition Network for RGBT Tracking." TNNLS (2022).
  [[paper](https://ieeexplore.ieee.org/document/9737634)] 

- **TFNet:** Zhu, Yabin and Li, Chenglong and Tang, Jin and Luo, Bin and Wang, Liang.<br />
  "RGBT Tracking by Trident Fusion Network." TCSVT (2022).
  [[paper](https://ieeexplore.ieee.org/document/9383014)] 

- Mingzheng Feng, Jianbo Su
  .<br />
  "Learning reliable modal weight with transformer for robust RGBT tracking." KBS (2022).
  [[paper](https://www.sciencedirect.com/science/article/pii/S0950705122004579)] 


#### 2021
- **JMMAC:** Zhang, Pengyu and Zhao, Jie and Bo, Chunjuan and Wang, Dong and Lu, Huchuan and Yang, Xiaoyun.<br />
  "Jointly Modeling Motion and Appearance Cues for Robust RGB-T Tracking." TIP (2021).
  [[paper](https://ieeexplore.ieee.org/document/9364880/)] 
  [[code](https://github.com/zhang-pengyu/JMMAC)]

- **ADRNet:** Pengyu Zhang, Dong Wang, Huchuan Lu, Xiaoyun Yang.<br />
  "Learning Adaptive Attribute-Driven Representation for Real-Time RGB-T Tracking." IJCV (2021).
  [[paper](https://github.com/zhang-pengyu/ADRNet/blob/main/Zhang_IJCV2021_ADRNet.pdf)] 
  [[code](https://github.com/zhang-pengyu/ADRNet)]

- **SiamCDA:** Zhang, Tianlu and Liu, Xueru and Zhang, Qiang and Han, Jungong.<br />
  "SiamCDA: Complementarity-and distractor-aware RGB-T tracking based on Siamese network." TCSVT (2021).
  [[paper](https://ieeexplore.ieee.org/abstract/document/9399460/)] 
  [[code](https://github.com/Tianlu-Zhang/LSS-Dataset)]

- Wang, Yong and Wei, Xian and Tang, Xuan and Shen, Hao and Zhang, Huanlong.<br />
  "Adaptive Fusion CNN Features for RGBT Object Tracking." TITS (2021).
  [[paper](https://ieeexplore.ieee.org/document/9426573)] 

- **M5L:** Zhengzheng Tu, Chun Lin, Chenglong Li, Jin Tang, Bin Luo.<br />
  "M5L: Multi-Modal Multi-Margin Metric Learning for RGBT Tracking." TIP (2021).
  [[paper](https://arxiv.org/abs/2003.07650)] 

- **CBPNet:** Qin Xu, Yiming Mei, Jinpei Liu, and Chenglong Li.<br />
  "Multimodal Cross-Layer Bilinear Pooling for RGBT Tracking." TMM (2021).
  [[paper](https://ieeexplore.ieee.org/document/9340007/)] 

- **MANet++:** Andong Lu, Chenglong Li, Yuqing Yan, Jin Tang, Bin Luo.<br />
  "RGBT Tracking via Multi-Adapter Network with Hierarchical Divergence Loss." TIP (2021).
  [[paper](https://arxiv.org/abs/2011.07189)] 

- **CMR:** Li, Chenglong and Xiang, Zhiqiang and Tang, Jin and Luo, Bin and Wang, Futian.<br />
  "RGBT Tracking via Noise-Robust Cross-Modal Ranking." TNNLS (2021).
  [[paper](https://ieeexplore.ieee.org/document/9406193/)] 

- **GCMP:** Rui Yang, Xiao Wang, Chenglong Li, Jinmin Hu, Jin Tang.<br />
  "RGBT tracking via cross-modality message passing." Neurocomputing (2021).
  [[paper](https://dl.acm.org/doi/10.1016/j.neucom.2021.08.012)] 

- **HDINet:** Mei, Jiatian and Zhou, Dongming and Cao, Jinde and Nie, Rencan and Guo, Yanbu.<br />
  "HDINet: Hierarchical Dual-Sensor Interaction Network for RGBT Tracking." IEEE Sensors Journal (2021).
  [[paper](https://ieeexplore.ieee.org/abstract/document/9426927)] 

#### 2020
- **CMPP:** Chaoqun Wang, Chunyan Xu, Zhen Cui, Ling Zhou, Tong Zhang, Xiaoya Zhang, Jian Yang.<br />
  "Cross-Modal Pattern-Propagation for RGB-T Tracking."CVPR (2020).
  [[paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Wang_Cross-Modal_Pattern-Propagation_for_RGB-T_Tracking_CVPR_2020_paper.pdf)] 

- **CAT:** Chenglong Li, Lei Liu, Andong Lu, Qing Ji, Jin Tang.<br />
  "Challenge-Aware RGBT Tracking." ECCV (2020).
  [[paper](https://ar5iv.labs.arxiv.org/abs/2007.13143)] 

- **FANet:** Yabin Zhu, Chenglong Li, Bin Luo, Jin Tang .<br />
 "Quality-Aware Feature Aggregation Network for Robust RGB-T Tracking." TIV (2020).
  [[paper](https://arxiv.org/abs/1811.09855)] 


#### 2019
- **mfDiMP:** Lichao Zhang, Martin Danelljan, Abel Gonzalez-Garcia, Joost van de Weijer, Fahad Shahbaz Khan.<br />
  "Multi-Modal Fusion for End-to-End RGB-T Tracking." ICCVW (2019).
  [[paper](https://arxiv.org/abs/1908.11714)] 
  [[code](https://github.com/zhanglichao/end2end_rgbt_tracking)]

- **DAPNet:** Yabin Zhu, Chenglong Li, Bin Luo, Jin Tang, Xiao Wang.<br />
  "Dense Feature Aggregation and Pruning for RGBT Tracking." ACM MM (2019).
  [[paper](https://arxiv.org/abs/1907.10451)] 

- **DAFNet:** Yuan Gao, Chenglong Li, Yabin Zhu, Jin Tang, Tao He, Futian Wang.<br />
  "Deep Adaptive Fusion Network for High Performance RGBT Tracking." ICCVW (2019).
  [[paper](https://openaccess.thecvf.com/content_ICCVW_2019/html/VISDrone/Gao_Deep_Adaptive_Fusion_Network_for_High_Performance_RGBT_Tracking_ICCVW_2019_paper.html)] 
  [[code](https://github.com/mjt1312/DAFNet)]

- **MANet:** Chenglong Li, Andong Lu, Aihua Zheng, Zhengzheng Tu, Jin Tang.<br />
  "Multi-Adapter RGBT Tracking." ICCV (2019).
  [[paper](https://arxiv.org/abs/1907.07485)] 
  [[code](https://github.com/Alexadlu/MANet)]



## Miscellaneous
### Datasets
| Dataset | Pub. & Date  | WebSite | Introduction |
|:-----:|:-----:|:-----:|:-----:|
|  [WebUAV-3M](https://arxiv.org/abs/2201.07425)   |   TPAMI-2023   |  [WebUAV-3M](https://github.com/983632847/WebUAV-3M)  |  4500 videos, 3.3 million frames, UAV tracking, Vision-language-audio |  
|  [UniMod1K](https://link.springer.com/article/10.1007/s11263-024-01999-8)   |   IJCV-2024  |  [UniMod1K](https://github.com/xuefeng-zhu5/UniMod1K)  |  1050 video  pairs, 2.5 million frames, Vision-depth-language  |  
|  [QuadTrack600](https://arxiv.org/abs/2503.11218)   |   arXiv-2025  |  [QuadTrack600](https://arxiv.org/abs/2503.11218)  |  600 video  pairs, 348.7 K frames, RGB-TIR-Language-Event |  
|  [UniBench300](https://arxiv.org/abs/2508.10655)   |   ACM MM-2025  |  [UniBench300](https://github.com/Zhangyong-Tang/UniBench300)  |  A unified benchmark with 100 RGBT sequences, 100 RGBD sequences, and 100 RGBE sequences, 368.1K frames  |  
|  [RGBDT500](https://arxiv.org/abs/2509.24741)   |   NeurIPS-2025  |  [RGBDT500](https://arxiv.org/abs/2509.24741)  |  A multi-modal tracking dataset contained 500 videos with synchronised frames across RGB, depth, and thermal infrared modalities  |  
|  [MM-UAV](https://arxiv.org/abs/2511.18344)   |   arXiv-2025  |  [MM-UAV](https://xuefeng-zhu5.github.io/MM-UAV/)  |  The first large-scale benchmark for Multi-Modal UAV Tracking, integrating three key sensing modalities (RGB, infrared (IR), and event signals), with 1,321 video sequences and 2.8 million annotated frames |
|  [VDT1k](https://ieeexplore.ieee.org/document/11494035)   |   TCSVT-2026  |  [VDT1k](https://github.com/yan245836977/VDT1k)  |  1,325 RGB-D-T image sequences (totaling 240k RGBDT image pairs)  | 

### Papers
#### 2026
- **MTPAT:** Zixuan Wang, Baojie Fan, Jiajun Ai.<br />
  "Multi-modal tracking via proxy auxiliary token guided cross-modal fusion." PR (2026).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S0031320326025951)]
  
- Wang, Jiahao and Ma, Zhenyu and Wang, Xinyi and Wang, Jingyu.<br />
  "Towards Unified yet Specialized Multimodal Visual Tracking via Mixture-of-Experts." TCSVT (2026).
  [[paper](https://doi.org/10.1109/TCSVT.2026.3760544)]
  
- Yanze Wang, Jinxu Huo, Jie Li, Mandong Hu.<br />
  "Response-Guided Content Takeover for Multimodal Object Tracking under Abrupt Illumination Degradation." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2612.09727)] 
  [[code](https://github.com/wangyanze123456/rdtnew)]
  
- **HiGRTrack:** Mingzhe Liu, Junkai Ding, Zhihao Chen, Yihan Ba, Yuk-Kit Hou, Junhan Sun, Weiyang Huang, Hang Guo, Tao Dai.<br />
  "HiGRTrack: Hierarchical Gated Residual Collaboration for RGB-D-T Object Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2611.39786)]
  
- **Diff-MM:** Xuan, Shiyu and Li, Zechao and Tang, Jinhui and Zhao, Maocheng.<br />
  "Diff-MM: Exploring Pre-Trained Text-to-Image Generation Models for Unified Multi-Modal Object Tracking." TPAMI (2026).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11668692)]
  
- **CCLT:** Xingyu Tan, Chun Liu, Qing Song, Mengjie Hu.<br />
  "CCLT: Correction-Conditioned Low-Rank Exchange for Parameter-Efficient RGB-X Tracking." The Visual Computer (2026).
  [[paper](https://www.researchsquare.com/article/rs-11441577/v1)]
  
- **SiM:** Yao Chen, Ding Ma, Guancheng Jia, Yufei Zha.<br />
  "SiM: Event-Driven Temporal Modeling for Robust Any-Modal Visual Tracking." ACM MM (2026).
  [[paper](https://dl.acm.org/doi/10.1145/3767308.3835885)]
  
- **Fed-MAPTrack:** Xiangyu Liu, Yijie Shen, Yue Yin, Zhitong Yin, Yongqi Pan, Wentao Fan.<br />
  "Fed-MAPTrack: Federated Modality-aware Prompt Tuning for RGB-X Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2610.34939)]
  
- **UniMergeTrack:** Shiao Wang, Xiao Wang, Yuhe Ding, Jiarui Xu, Zikang Yan, Bo Jiang, Yonghong Tian, Jin Tang.<br />
  "UniMergeTrack: Hierarchical Model Merging for General RGB-X Visual Object Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2610.13053)] 
  [[code](https://github.com/Event-AHU/OpenEvTracking)]
  
- **M3VTrack:** Kaixiang Yan a, Xue Wang b, Cong Bi a, Qingsong Zhao a, Wenhua Qian.<br />
  "Multi-modal and multi-view object tracking via sequential probability distribution fusion." Information Fusion (2026).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S1566253526006780)]
  
- **PSMTrack:** Zixuan Wang, Baojie Fan, Jiajun Ai & Wenzhang Zhou.<br />
  "Progressively Spiral Mamba Fusion for Multimodal Tracking." ECCV (2026).
  [[paper](https://link.springer.com/chapter/10.1007/978-3-032-37335-9_4)]
  
- Zhang, Zixuan and Wang, Mianzhao and Shi, Fan and Jia, Chen and Cheng, Xu and Chen, Shengyong.<br />
  "Generative Multi-Modal Tracking via Generative Feature Fusion and Stepwise Cascaded Prompting." IEEE Transactions on Multimedia (2026).
  [[paper](https://ieeexplore.ieee.org/document/11673076)]
  
- **SwitchTrack:** Yixin Xu and Wenkang Zhang and Tianyang Xu and Jinhui Wu and Qiang Wang and Wankou Yang.<br />
  "Adaptive Multimodal Visual Tracking via Parameter-Efficient Vision Transformers." Neural Networks (2026).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S0893608026009895)]
  
- **TATrack:** Cui, Zequan and Li, Ning and Mo, Zhiyi and Liang, Qihua and Song, Shuxiang and Zhong, Bineng.<br />
  "Temporally Evolving Visual Memory and Adaptive Language Refinement for Object Tracking." TCSVT (2026).
  [[paper](https://ieeexplore.ieee.org/document/11655933)]
  
- **AnyTrack:** Hao Li, Yunzhi Zhuge, Wenning Hao, Pingping Zhang, Xiaoxiong Zhang, Dong Wang, Huchuan Lu.<br />
  "AnyTrack: Unifying Visual Object Tracking with Any Modalities." ACM MM (2026).
  [[paper](https://arxiv.org/abs/2608.06773)] 
  [[code](https://github.com/IdolLab/AnyTrack)]
  
- **DTrack:** Yuqi Li, Yuedong Tan, Huiran Duan, Weilun Feng, Chuanguang Yang, Zhulin An, Zongwei Wu, Shiping Wen, Tingwen Huang, Yingli Tian.<br />
  "Towards Compact Unified Multimodal Tracking: Synergizing Knowledge Distillation with Structural Pruning." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2608.01488)]
  
- **ACTrack:** Wenrui Cai, Yuzhe Li, Qingjie Liu, Yunhong Wang.<br />
"Models as Tools: An Agentic Coordination Framework for Unified Multimodal Visual Tracking." ArXiv (2026).
[[paper](https://arxiv.org/abs/2608.00847)]

- **DTTrack:** Liang, Yijun and Chen, Ziyi and Chen, Yewang and Chen, Yun and Li, Dilong and Liu, Weiquan and Wang, Cheng and Li, Jonathan.<br />
  "DTTrack: Metric-Guided Dynamic Template Tracking Network." TCSVT (2026).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11595036)]
  
- **M3FusionTrack:** Haiwen Ying, et al.<br />
  "M3FusionTrack: All-Weather Visual Object Tracking via a Multi-modal Multi-frequency Foundation Model with Adaptive Gated Fusion." ArXiv (2026).
  [[paper](https://www.researchsquare.com/article/rs-9732826/v1)] 
  [[code](https://anonymous.4open.science/r/M3fusiontrack-3B11)]
  
- **Switcher:** He Wang and Tianyang Xu and Zhangyong Tang and Xiao-Jun Wu and Josef Kittler.<br />
  "Switcher: Adaptive framework for unified and customised multi-modal object tracking." PR (2026).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S0031320326009878)] 
  [[code](https://github.com/ouha1998/Switcher)]
  
- **OneTrackerV2:** Lingyi Hong, Jinglun Li, Xinyu Zhou, Kaixun Jiang, Pinxue Guo, Zhaoyu Chen, Runze Li, Xingdong Sheng, Wenqiang Zhang.<br />
  "Unified Multimodal Visual Tracking with Dual Mixture-of-Experts." ICML (2026).
  [[paper](https://arxiv.org/abs/2605.03716)]
  
- **PoATrack:** Yang, Hongtao and Zhong, Bineng and Zheng, Yaozong and Liang, Qihua and Zhu, Zhiruo and Song, Shuxiang.<br />
  "Unified Multi-Modal Tracking via Proxy Visual Prompts." IEEE TASE (2026).
  [[paper](https://ieeexplore.ieee.org/document/11505919)]
    
- **TOTrack:** Yan, Kaixiang and Qian, Wenhua and Cao, Jinde and Bi, Cong and Gan, Rufei.<br />
  "Visual object tracking via integrating images of visible, thermal, and depth modalities." TCSVT (2026).
  [[paper](https://ieeexplore.ieee.org/document/11494035)] 
  [[code](https://github.com/yan245836977/VDT1k)]
  
- **SEATrack:** Junbin Su and Ziteng Xue and Shihui Zhang and Kun Chen and Weiming Hu and Zhipeng Zhang.<br />
  "SEATrack: Simple, Efficient, and Adaptive Multimodal Tracker." CVPR (2026).
  [[paper](https://arxiv.org/abs/2604.12502)] 
  [[code](https://github.com/AutoLab-SAI-SJTU/SEATrack)]
  
- Boyue Xu and Ruichao Hou and Tongwei Ren and Dongming Zhou and Gangshan Wu and Jinde Cao.<br />
  "Learning Frequency and Memory-Aware Prompts for Multi-Modal Object Tracking." PR (2026).
  [[paper](https://www.sciencedirect.com/science/article/pii/S003132032600498X)] 
  [[code](https://github.com/xuboyue1999/mmtrack.git)]
  
- **PATrack:** He Wang, Tianyang Xu, Zhangyong Tang, Xiao-Jun Wu, Josef Kittler.<br />
  "Learning Progressive Adaptation for Multi-Modal Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2603.21100)] 
  [[code](https://github.com/ouha1998/Learning-Progressive-Adaptation-for-Multi-Modal-Tracking)]
  
- **SDMoEA:** Yabin Zhu, Jianqi Li, Chenglong Li, Jiaxiang Wang, Chengjie Gu, Jin Tang.<br />
  "Sparse-Dense Mixture of Experts Adapter for Multi-Modal Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2603.13719)] 

- **Uni-MDTrack:** Wenrui Cai, Zhenyi Lu, Yuzhe Li, Yongchao Feng, Jinqing Zhang, Qingjie Liu, Yunhong Wang.<br />
  "Uni-MDTrack: Learning Decoupled Memory and Dynamic States for Parameter-Efficient Visual Tracking in All Modality." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2603.14452)]
  
- **DSPT:** Gang He and Long Gao and Yuze Ke and Haijun Chen and Yan Jiang.<br />
  "Multi-modal object tracking with detailed spatial prompt learning." Pattern Recognition (2026).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S0031320326003985)] 
  [[code](https://github.com/sewkyz1/DSPT)]
  
- **UBATrack:** Qihua Liang, Liang Chen, Yaozong Zheng, Jian Nong, Zhiyi Mo, Bineng Zhong.<br />
  "UBATrack: Spatio-Temporal State Space Model for General Multi-Modal Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2601.14799)]
  
- **SATA:** Tianlu Zhang, Qiang Zhang, Guiguang Ding, Jungong Han.<br />
  "Tracking and Segmenting Anything in Any Modality." AAAI (2026).
  [[paper](https://arxiv.org/abs/2511.19475)]

- **MDTrack:** Shilei Wang; Pujian Lai; Dong Gao; Jifeng Ning; GongCheng.<br />
  "Exploring Modality-Aware Fusion and Decoupled Temporal Propagation for Multi-Modal Object Tracking." AAAI (2026).
  [[paper](https://arxiv.org/abs/2603.09287)]
  [[code](https://github.com/wsumel/MDTrack)]

#### 2025
- **AMVTrack:** Wang, Jiahao and Liu, Fang and Jiao, Licheng and Wang, Hao and Li, Shuo and Li, Lingling and Chen, Puhua and Liu, Xu and Ma, Wenping and Wang, Xinyi.<br />
  "Adaptive Multi-Modal Visual Tracking With Dynamic Semantic Prompts." TMM (2026).
  [[paper](https://ieeexplore.ieee.org/document/11248958)]
  
- **UAUTrack:** Qionglin Ren, Dawei Zhang, Chunxu Tian, Dan Zhang.<br />
  "UAUTrack: Towards Unified Multimodal Anti-UAV Visual Tracking." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2512.02668)]

- **DIMTrack:** Yuhan Zhao, et al.<br />
  "DIMTrack: Dynamic Neuron-Based RGBX Tracking for Multimodal Visual Cross-Modal Interaction." DSP (2025).
  [[paper](https://www.sciencedirect.com/science/article/pii/S1051200425008437)]   
  
- **SMUTrack:** Wu, Jiajia, Haorui Zuo, Yuxing Wei, Meihui Li, and Jianlin Zhang.<br />
  "Unified Multi-Modal Object Tracking Through Spatial–Temporal Propagation and Modality Synergy." Journal of Imaging(2025).
  [[paper](https://doi.org/10.3390/jimaging11120421)]
  
- **MM-UAV:** Tianyang Xu, Jinjie Gu, Xuefeng Zhu, XiaoJun Wu, Josef Kittler.<br />
  "A Tri-Modal Dataset and a Baseline System for Tracking Unmanned Aerial Vehicles." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2511.18344)] 
  [[code](https://xuefeng-zhu5.github.io/MM-UAV/)]
  
- **MPTrack:** Xueqi Li, Yongjun Zhang, Jianqiang Xia, Fang Dong, Yuanyuan Wang, Yushe Cao, Junze Zhang, Dianxi Shi.<br />
  "Memory Prompt for Multi-Modal Visual Object Tracking." ECAI (2025).
  [[paper](https://ebooks.iospress.nl/volumearticle/75765)]
  
- **SMSTracker:** Sixian Chan, Zedong Li, Wenhao Li, Shijian Lu, Chunhua Shen, Xiaoqin Zhang.<br />
  "SMSTracker: Tri-path Score Mask Sigma Fusion for Multi-Modal Tracking." ICCV (2025).
  [[paper](https://openaccess.thecvf.com/content/ICCV2025/html/Chan_SMSTracker_Tri-path_Score_Mask_Sigma_Fusion_for_Multi-Modal_Tracking_ICCV_2025_paper.html)] 
  [[code](https://github.com/Leezed525/SMSTracker)]
  
- **FA3T:** Jiahao Wang, Fang Liu, Licheng Jiao, Hao Wang, Shuo Li, Lingling Li, Puhua Chen, Xu Liu, Xinyi Wang.<br />
  "FA3T: Feature-Aware Adversarial Attacks for Multi-modal Tracking." ACM MM (2025).
  [[paper](https://dl.acm.org/doi/abs/10.1145/3746027.3755155)]
  
- **UniSOT:** Ma, Yinchao and Tang, Yuyang and Yang, Wenfei and Zhang, Tianzhu and Zhou, Xu and Wu, Feng.<br />
  "UniSOT: a Unified Framework for Multi-Modality Single Object Tracking." TPAMI (2025).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11202681)]
  
- **RDTTrack & RGBDT500:** Xue-Feng Zhu, Tianyang Xu, Yifan Pan, Jinjie Gu, Xi Li, Jiwen Lu, Xiao-Jun Wu, Josef Kittler.<br />
  "Collaborating Vision, Depth, and Thermal Signals for Multi-Modal Tracking: Dataset and Algorithm." NeurIPS (2025).
  [[paper](https://arxiv.org/abs/2509.24741)]
  [[code](https://github.com/xuefeng-zhu5/RDTTrack)]
  [[website](https://xuefeng-zhu5.github.io/RGBDT500/)]
  
- **MFATrack:** Ziyu Li, Na You, Tanqing Sun, Mingjia Wang, Xianjun Zhang & Yuping Feng.<br />
  "MFATrack: multi-modal fusion tracking network with adapter tunning." Signal, Image and Video Processing (2025).
  [[paper](https://link.springer.com/article/10.1007/s11760-025-04779-0)]
  
- **SRTrack:** Zhiwen Chen, Jinjian Wu, Zhiyu Zhu, Yifan Zhang, Guangming Shi, Junhui Hou.<br />
  "Optimizing Multi-Modal Trackers via Sensitivity-aware Regularized Tuning." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2508.17488)] 
  [[code](https://github.com/zhiwen-xdu/SRTrack)]
  
- **UniBench300:** Zhangyong Tang, Tianyang Xu, Xuefeng Zhu, Chunyang Cheng, Tao Zhou, Xiaojun Wu, Josef Kittler.<br />
  "Serial Over Parallel: Learning Continual Unification for Multi-Modal Visual Object Tracking and Benchmarking." ACM MM (2025).
  [[paper](https://arxiv.org/abs/2508.10655)] 
  [[code](https://github.com/Zhangyong-Tang/UniBench300)]
  
- **DMTrack:** Weihong Li, Shaohua Dong, Haonan Lu, Yanhao Zhang, Heng Fan, Libo Zhang.<br />
  "DMTrack: Spatio-Temporal Multimodal Tracking via Dual-Adapter." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2508.01592)]
  
- **UM-ODTrack:** Yaozong Zheng, Bineng Zhong, Qihua Liang, Shengping Zhang, Guorong Li, Xianxian Li, Rongrong Ji.<br />
  "Towards Universal Modal Tracking with Online Dense Temporal Token Learning." TPAMI (2025).
  [[paper](https://arxiv.org/abs/2507.20177)] 
  [[code](https://github.com/GXNU-ZhongLab/ODTrack)]
  
- **MPVT:** Xie, Jianyu, Yan Fu, Junlin Zhou, Tianxiang He, Xiaopeng Wang, Yuke Fang, and Duanbing Chen.<br />
  "MPVT: An Efficient Multi-Modal Prompt Vision Tracker for Visual Target Tracking." Applied Sciences  (2025).
  [[paper](https://www.mdpi.com/2076-3417/15/14/7967)]

- **XTrack:** Yuedong Tan, Zongwei Wu, Yuqian Fu, Zhuyun Zhou, Guolei Sun, Eduard Zamfi, Chao Ma, Danda Pani Paudel, Luc Van Gool, Radu Timofte.<br />
  "XTrack: Multimodal Training Boosts RGB-X Video Object Trackers." ICCV (2025).
  [[paper](https://arxiv.org/abs/2405.17773)] 
  [[code](https://github.com/supertyd/XTrack)]
    
- **FlexTrack:** Yuedong Tan, Jiawei Shao, Eduard Zamfir, Ruanjun Li, Zhaochong An, Chao Ma, Danda Paudel, Luc Van Gool, Radu Timofte, Zongwei Wu.<br />
  "What You Have is What You Track: Adaptive and Robust Multimodal Tracking." ICCV (2025).
  [[paper](https://arxiv.org/abs/2507.05899)] 
  [[code](https://github.com/supertyd/FlexTrack/tree/main)]
  
- **VMDA:** Boyue Xu, Ruichao Hou, Tongwei Ren, Gangshan Wu.<br />
  "Visual and Memory Dual Adapter for Multi-Modal Object Tracking." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2506.23972)] 
  [[code](https://github.com/xuboyue1999/mmtrack.git)]
  
- **CSTrack:** X. Feng, D. Zhang, S. Hu, X. Li, M. Wu, J. Zhang, X. Chen, K. Huang.<br />
  "CSTrack: Enhancing RGB-X Tracking via Compact Spatiotemporal Features." ICML (2025).
  [[paper](https://arxiv.org/abs/2505.19434)] 
  [[code](https://github.com/XiaokunFeng/CSTrack)]
  
- **M3Track:** Tang, Zhangyong and Xu, Tianyang and Wu, Xiao-jun and Kittler, Josef.<br />
  "M3Track: Meta-Prompt for Multi-Modal Tracking." SPL (2025).
  [[paper](https://ieeexplore.ieee.org/abstract/document/10949728)] 
  [[code](https://github.com/Zhangyong-Tang/M3Track)]
  
- **TransCMD:** Tianlu Zhang; Qiang Zhang; Kurt Debattista; Jungong Han.<br />
  "Cross-Modality Distillation for Multi-modal Tracking." TPAMI (2025).
  [[paper](https://ieeexplore.ieee.org/document/10943265)] 
  [[code](https://github.com/Tianlu-Zhang/TransCMD)]
  
- **QuadFusion:** Andong Lu, Mai Wen, Jinhu Wang, Yuanzhi Guo, Chenglong Li, Jin Tang, Bin Luo.<br />
  "Towards General Multimodal Visual Tracking." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2503.11218)] 
 
- **UASTrack:** He Wang, Tianyang Xu, Zhangyong Tang, Xiao-Jun Wu, Josef Kittler.<br />
  "UASTrack: A Unified Adaptive Selection  Framework with Modality-Customization in Single  Object Tracking." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2502.18220)] 
  [[code](https://github.com/wanghe/UASTrack.)]

- **LightFC-X:** Yunfeng Li, Bo Wang, Ye Li.<br />
  "LightFC-X: Lightweight Convolutional Tracker for RGB-X Tracking." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2502.18143)] 
  [[code](https://github.com/LiYunfengLYF/LightFC-X)]

- **APTrack:** Xiantao Hu, Bineng Zhong, Qihua Liang, Zhiyi Mo, Liangtao Shi, Ying Tai, Jian Yang.<br />
  "Adaptive Perception for Unified Visual Multi-modal Object Tracking." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2502.06583)]
  
- **SUTrack:** Xin Chen, Ben Kang, Wanting Geng, Jiawen Zhu, Yi Liu, Dong Wang, Huchuan Lu.<br />
  "SUTrack: Towards Simple and Unified Single Object Tracking." AAAI (2025).
  [[paper](https://arxiv.org/abs/2412.19138)] 
  [[code](https://github.com/chenxin-dlut/SUTrack)]

- **STTrack:** Xiantao Hu, Ying Tai, Xu Zhao, Chen Zhao, Zhenyu Zhang, Jun Li, Bineng Zhong, Jian Yang.<br />
  "Exploiting Multimodal Spatial-temporal Patterns for Video Object Tracking." AAAI (2025).
  [[paper](https://arxiv.org/abs/2412.15691)] 
  [[code](https://github.com/NJU-PCALab/STTrack)]

#### 2024
- **EMTrack:** Liu, Chang and Guan, Ziqi and Lai, Simiao and Liu, Yang and Lu, Huchuan and Wang, Dong.<br />
  "EMTrack: Efficient Multimodal Object Tracking." TCSVT (2024).
  [[paper](https://ieeexplore.ieee.org/abstract/document/10747517)]

- **VPLMMT:** Simiao Lai, Yuntao Wei, Dong Wang & Huchuan Lu .<br />
  "Visual Prompt with Larger Model for Multi-modal Tracking." ICPR (2024).
  [[paper](https://link.springer.com/chapter/10.1007/978-3-031-88217-3_20)] 

- **MixRGBX:** Meng Sun and Xiaotao Liu and Hongyu Wang and Jing Liu.<br />
  "MixRGBX: Universal multi-modal tracking with symmetric mixed attention." Neurocomputing (2024).
  [[paper](https://www.sciencedirect.com/science/article/pii/S0925231224010452#sec4)] 

- **OneTracker:** Lingyi Hong, Shilin Yan, Renrui Zhang, Wanyun Li, Xinyu Zhou, Pinxue Guo, Kaixun Jiang, Yiting Chen, Jinglun Li, Zhaoyu Chen, Wenqiang Zhang.<br />
  "OneTracker: Unifying Visual Object Tracking with Foundation Models and Efficient Tuning." CVPR (2024).
  [[paper](https://arxiv.org/abs/2403.09634)] 

- **SDSTrack:** Xiaojun Hou, Jiazheng Xing, Yijie Qian, Yaowei Guo, Shuo Xin, Junhao Chen, Kai Tang, Mengmeng Wang, Zhengkai Jiang, Liang Liu, Yong Liu.<br />
  "SDSTrack: Self-Distillation Symmetric Adapter Learning for Multi-Modal Visual Object Tracking." CVPR (2024).
  [[paper](https://arxiv.org/abs/2403.16002)] 
  [[code](https://github.com/hoqolo/SDSTrack)]

- **Un-Track:** Zongwei Wu, Jilai Zheng, Xiangxuan Ren, Florin-Alexandru Vasluianu, Chao Ma, Danda Pani Paudel, Luc Van Gool, Radu Timofte.<br />
  "Single-Model and Any-Modality for Video Object Tracking." CVPR (2024).
  [[paper](https://arxiv.org/abs/2311.15851)] 
  [[code](https://github.com/Zongwei97/UnTrack)]

- **ELTrack:** Alansari, Mohamad and Alnuaimi, Khaled and Alansari, Sara and Werghi, Naoufel and Javed, Sajid.<br />
  "ELTrack: Correlating Events and Language for Visual Tracking." ArXiv (2024).
  [[paper](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4764503)] 
  [[code](https://github.com/HamadYA/ELTrack-Correlating-Events-and-Language-for-Visual-Tracking)]

- **KSTrack:** He, Yuhang and Ma, Zhiheng and Wei, Xing and Gong, Yihong.<br />
  "Knowledge Synergy Learning for Multi-Modal
  Tracking." TCSVT (2024).
  [[paper](https://ieeexplore.ieee.org/document/10388341)] 

- **SeqTrackv2:** Xin Chen, Ben Kang, Jiawen Zhu, Dong Wang, Houwen Peng, Huchuan Lu.<br />
  "Unified Sequence-to-Sequence Learning for Single- and Multi-Modal Visual Object Tracking." ArXiv (2024).
  [[paper](https://arxiv.org/abs/2304.14394)] 
  [[code](https://github.com/chenxin-dlut/SeqTrackv2)]

#### 2023
- **ViPT:** Jiawen Zhu, Simiao Lai, Xin Chen, Dong Wang, Huchuan Lu.<br />
  "Visual Prompt Multi-Modal Tracking." CVPR (2023).
  [[paper](https://arxiv.org/abs/2303.10826)] 
  [[code](https://github.com/jiawen-zhu/ViPT)]


#### 2022

- **ProTrack:** Jinyu Yang, Zhe Li, Feng Zheng, Aleš Leonardis, Jingkuan Song.<br />
  "Prompting for Multi-Modal Tracking." ACM MM (2022).
  [[paper](https://arxiv.org/abs/2207.14571)] 

## Hyperspectral Object Tracking
### Datasets
Coming soon.

### Papers
#### 2026
- **SparseMoE:** Gao, Long and Gao, Songyuheng and Zhang, Yunhe and He, Gang and Xie, Weiying and Lia, Yunsong.<br />
  "Sparse Spectral Mixture-of-Experts Learning for Hyperspectral Object Tracking." TIP (2026).
  [[paper](https://doi.org/10.1109/TIP.2026.3758233)] 
  [[code](https://github.com/lgao001/SparseMoE)]
  
- **DSMTrack:** Zhang, Di and Yang, Kunpeng and Li, Dian and Jing, Xiongxiong and He, Xin and Ma, Huifang.<br />
  "DSMTrack: Decoupling Spectral Information with Bidirectional Mamba for Reliable Interaction in Hyperspectral Object Tracking." TGRS (2026).
  [[paper](https://xplorestaging.ieee.org/document/11816277)] 
  [[code](https://github.com/RSII-NWNU/DSMTrack)]
  
- **HyMamba:** L Gao, Y Zhang, S Gao, Y Jiang, W Xie, Y Li.<br />
  "Mamba-Based Unified Cross-Depth and Temporal Spectral Learning for Hyperspectral Object Tracking." TCSVT (2026).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11769758)] 
  [[code](https://github.com/lgao001/HyMamba)]
  
- **SProTrack:** Wangshu Cai, Jun Zhou, Lei Wang, Mohammad Aminul Islam, Xu Han, Kuldip Paliwal.<br />
  "Latent Spectral Prompting for Multimodal Hyperspectral Object Tracking." WACV (2026).
  [[paper](https://arxiv.org/abs/2611.02512)]
  
- **UnHOT:** Simiao Lai; Yang Liu; Dong Wang; Huchuan Lu.<br />
  "UnHOT: Towards simple and unified hyperspectral object tracking." TIP (2026).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11744633)] 
  [[code](https://github.com/laisimiao/UnHOT)]
  
- **HyperDAM:** Ryoga Yuzawa, Tasuku Takagi.<br />
"HyperDAM: Hyperspectral Distractor-Aware Memory with Amodal Expansion for SAM 3 Tracking." ArXiv (2026).
[[paper](https://arxiv.org/abs/2609.34396)]


- **UST-Net:** Yanni Dong; Jiaqi Zhang; Xiaole Han; Jiawei Zhou.<br />
  "UST-Net: Unified Spatial–Spectral–Temporal Modeling for Adaptive Hyperspectral Object Tracking." TGRS (2026).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11701388)]
  
- **HucrTrack:** Chen, Yuzeng and Yuan, Qiangqiang and Xie, Hong and Su, Xin and Tang, Yuqi and Guan, Renxiang and Liu, Li and Liu, Xinwang and Zhang, Liangpei.<br />
  "Beyond Stepwise Modeling: Towards a Unified Contextual Reasoning Framework for Hyperspectral Video Object Tracking." TIP (2026).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11677293)]
  
- **SSTP:** Yan, Xiaoyue and Xu, Tingfa and Qin, Haolin and Li, Tianhao and Li, Jianan.<br />
  "Spectral-Spatiotemporal Prompting for Multispectral UAV Tracking." TGRS (2026).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11667128)] 
  [[code](https://github.com/YXYbit/SSTP)]
  
- **MSP-Net:** Juliu Li, Hanlin Qin, Shuowen Yang, Jingjing Li, Yuedong Tan, Shuai Yuan, Huixin Zhou.<br />
  "MSP-Net: Manifold-Guided Spectral Prompt Network for Hyperspectral Object Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2608.09575)] 
  [[code](https://github.com/GGML668897/MSP-Net)]
  
- **HEATTrack:** Yan, Ling and Dong, Xueyan and Yang, Jian and Wang, Qi and Meng, Zhichao and Wang, Zhong and Dai, Yuchao.<br />
  "HEATTrack: History Evidence Injection and Target-Aware Prompting for Aerial Multispectral Single-Object Tracking." TGRS (2026).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11593902)]
  
- **TMMSAM2:** Fu, Xiyou and Zhang, Ting and Zhang, Xiaoyu and Lin, Mingying and Lv, Zijun and He, Wangquan and Ren, Qi and Xu, Meng and Jia, Sen.<br />
  "TMMSAM2: Tracker-Aided Multitemporal Memory SAM2 for Hyperspectral Object Tracking." TNNLS (2026).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11597947)]
  
- **CASS:** Chen, Yuzeng and Yuan, Qiangqiang and Zhong, Bineng and Hu, Xiantao and Zhou, Jie and Zhao, Xi and Su, Xin and Tang, Yuqi and Zhang, Liangpei.<br />
  "CASS: A Context-Aware Memory Framework with Spectral-Spatial Modulation for UAV Multispectral Video Tracking." TCSVT (2026).
  [[paper](https://ieeexplore.ieee.org/document/11586086)]
  
- **VLHTrack:** Rui Yao, Yuhong Zhang, Kunyang Sun, Hancheng Zhu, Jiaqi Zhao, Zhiwen Shao, Abdulmotaleb El Saddik.<br />
  "Vision-Language Guided Hyperspectral Object Tracking via Semantics Fusion and Contextual Template Updating." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2606.09167)]
  
- **FSMT:** Gao, Long and Liu, Zhuoyan and Zhang, Yunhe and Jiang, Yan and Xie, Weiying and Li, Yunsong.<br />
  "FSMT: Frequency-Spatial Mixture-of-Experts Hyperspectral Object Tracking." TCSVT (2026).
  [[paper](https://ieeexplore.ieee.org/document/11526988)] 
  [[code](https://github.com/lgao001/FSMT)]
  
- **E2EMPT:** Xu Han, Mohammad Aminul Islam, Lei Wang, Zekun Long, Guanmanyi Fu, Wangshu Cai, Kuldip K. Paliwal, Jun Zhou.<br />
  "End-to-End Unmixing with Material Prompts for Hyperspectral Object Tracking." ArXiv (2026).
  [[paper](https://arxiv.org/abs/2605.20569)] 
  [[code](https://github.com/han030927/E2EMPT)]
  
- **EA-Track:** Wei, Pengfei and Chen, Rui and Guo, Guomao and Xiong, Youqiang and Liu, Qiao and He, Zhenyu and Yuan, Di.<br />
  "Hyperspectral Object Tracking Method Based on General Expert Adapter." ICASSP (2026).
  [[paper](https://ieeexplore.ieee.org/document/11464759/)]
  
- **S3T-FFS:** Wang, Hanzheng and Li, Wei and Xia, Xiang-Gen and Cui, Bolun and Shi, Zhicheng and Lin, Hongyang.<br />
  "Bring KANs to Tracker: A Nonlinear Fusion Strategy Over Frequency Decoupling for Temporal Hyperspectral Object Tracking." TGRS (2026).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11367018)]
  
#### 2025
- **CSSTrack:** Zhuanfeng Li and Jing Wang and Jue Zhang and Dong Zhao and Guanyiman Fu and Jiangtao Wang and Jianfeng Lu.<br />
  "A Unified Spatial-Spectral-Temporal Network for Hyperspectral Object Tracking." PR (2025).
  [[paper](https://www.sciencedirect.com/science/article/pii/S0031320325016681)] 
  [[code](https://github.com/hscv/CSSTrack)]
  
- **BCR-Net:** Zhang, Jingyan, Zhizhong Zheng, Kang Ni, Nan Huang, Qichao Liu, and Pengfei Liu.<br />
  "Hyperspectral Object Tracking via Band and Context Refinement Network." Remote Sensing (2025).
  [[paper](https://doi.org/10.3390/rs17223689)]
  
- **MMOT:** Tianhao Li, Tingfa Xu, Ying Wang, Haolin Qin, Xu Lin, Jianan Li.<br />
  "MMOT: The First Challenging Benchmark for Drone-based Multispectral Multi-Object Tracking." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2510.12565)] 
  [[code](https://github.com/Annzstbl/MMOT)]
  
- **MSITrack:** Tao Feng, Tingfa Xu, Haolin Qin, Tianhao Li, Shuaihao Han, Xuyang Zou, Zhan Lv, Jianan Li.<br />
  "MSITrack: A Challenging Benchmark for Multispectral Single Object Tracking." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2510.06619)] 
  [[code](https://github.com/Fengtao191/MSITrack)]
  
- **HyMamba:** Long Gao, Yunhe Zhang, Yan Jiang, Weiying Xie, Yunsong Li.<br />
  "Hyperspectral Mamba for Hyperspectral Object Tracking." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2509.08265)] 
  [[code](https://github.com/lgao001/HyMamba)]
  
- **VSS:** Pengfei Wei, Liu Qiao, Zhenyu He, Di Yuan.<br />
  "A Multi-Stream Visual-Spectral-Spatial Adaptive Hyperspectral Object Tracking." ICMR (2025).
  [[paper](https://dl.acm.org/doi/abs/10.1145/3731715.3733262)] 

- **HyA-T:** Long Gao and Yunhe Zhang and Langkun Chen and Yan Jiang and Gang He and Weiying Xie and Yunsong Li.<br />
  "Domain Adapter for Visual Object Tracking based on Hyperspectral Video." Pattern Recognition (2025).
  [[paper](https://www.sciencedirect.com/science/article/abs/pii/S0031320325009574)] 

- **HyperTrack:** Tan, Yuedong and Sun, Wenfang and Li, Jingyuan and Hou, Shuwei and Li, Xiaobo and Wang, Zhe and Song, Beibei.<br />
  "HyperTrack: A Unified Network for Hyperspectral Video Object Tracking." TCSVT (2025).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11131287)] 
  [[code](https://github.com/supertyd/HyperTrack)]
  
- **SUIT:** Fengchao Xiong, Zhenxing Wu, Sen Jia, Yuntao Qian.<br />
  "SUIT: Spatial-Spectral Union-Intersection Interaction Network for Hyperspectral Object Tracking." ArXiv (2025).
  [[paper](https://arxiv.org/abs/2508.07250)] 
  [[code](https://github.com/bearshng/suit)]
  
- **SpectralTrack:** Chen, Yuzeng and Yuan, Qiangqiang and Xie, Hong and Tang, Yuqi and Xiao, Yi and He, Jiang and Guan, Renxiang and Liu, Xinwang and Zhang, Liangpei.<br />
  "Hyperspectral Video Tracking With Spectral–Spatial Fusion and Memory Enhancement." TIP (2025).
  [[paper](https://ieeexplore.ieee.org/abstract/document/11007172)] 
  [[code](https://github.com/YZCU/SpectralTrack)]
  
- **UBSTrack:** Islam, Mohammad Aminul and Zhou, Jun and Xing, Wangzhi and Gao, Yongsheng and Paliwal, Kuldip K.<br />
  "UBSTrack: Unified Band Selection and Multimodel Ensemble for Hyperspectral Object Tracking." TGRS (2025).
  [[paper](https://ieeexplore.ieee.org/document/11007116)] 
  [[code](https://github.com/aamin0102/UBSTrack/)]
  
- **HOPL:** Zhang, Lu and Yao, Rui and Zhang, Yuhong and Zhou, Yong and Hu, Fuyuan and Zhao, Jiaqi and Shao, Zhiwen.<br />
  "Historical Object-Aware Prompt Learning for Universal Hyperspectral Object Tracking." TOMM (2025).
  [[paper](https://dl.acm.org/doi/pdf/10.1145/3736581)] 
  [[code](https://github.com/rayyao/HOPL)]


#### 2024
- **Trans-DAT:** Wu, Yinan and Jiao, Licheng and Liu, Xu and Liu, Fang and Yang, Shuyuan and Li, Lingling.<br />
  "Domain Adaptation-Aware Transformer for Hyperspectral Object Tracking." TCSVT (2024).
  [[paper](https://ieeexplore.ieee.org/document/10491347)] 
  [[code](https://github.com/LianYi233/Trans-DAT)]
  
- **BihoT:** Hanzheng Wang, Wei Li, Xiang-Gen Xia, Qian Du.<br />
  "BihoT: A Large-Scale Dataset and Benchmark for Hyperspectral Camouflaged Object Tracking." ArXiv (2024).
  [[paper](https://arxiv.org/abs/2408.12232)]
  
#### 2020
- **HOT2020:** Fengchao Xiong, Jun Zhou, Yuntao Qian.<br />
  "Material Based Object Tracking in Hyperspectral Videos." TIP (2020).
  [[paper](https://ieeexplore.ieee.org/abstract/document/8960632)] 
  [[code](https://www.xiongfuli.com/cv/code/MHT_release.zip)]



## Others 
### RGBNIR, RGBS, etc
#### 2026
- **SonarT165:** Yunfeng Li, Bo Wang, Jiahao Wan, Xueyi Wu, Ye Li.<br />
  "SonarT165: A Large-scale Benchmark and STFTrack Framework for Acoustic Object Tracking." TIP (2026).
  [[paper](https://arxiv.org/abs/2504.15609)] 
  [[code](https://github.com/LiYunfengLYF/SonarT165)]
  
- **DeSSTrack:** Tao Liu and Haolan Lu and Lingji Xu and Jianming Miao.<br />
  "DeSSTrack: Decoupled search-centric temporal state transition for RGB-Sonar tracking." Expert Systems with Applications (2025).
  [[paper](https://www.sciencedirect.com/science/article/pii/S0957417426027582)] 
  [[code](https://github.com/Tao-GCPD/DeSSTrack)]
  
- **RSTracker:** Yang Yang, Yuan Cao, Wenyu Li, Beichen Li, Yue Lang.<br />
  "RSTracker: Robust Target Tracking in Radar Sequences." IEEE Internet of Things Journal (2025).
  [[paper](https://doi.org/10.1109/JIOT.2026.3755130)] 
  
#### 2025
- **VUOT & VTUTrack:** Qinghua Song, Xiaolei Wang .<br />
  "Efficient Transformer Network for Visible and Ultraviolet Object Tracking." CVM (2025).
  [[paper](https://link.springer.com/chapter/10.1007/978-981-96-5815-2_3)] 
[[dataset](https://drive.google.com/file/d/1f2FflhUTvfDERJ_j18Plk4XoOur_BLXN/view?usp=drive_link)]

#### 2024
- **GSOT3D:** Yifan Jiao, Yunhao Li, Junhua Ding, Qing Yang, Song Fu, Heng Fan, Libo Zhang.<br />
  "GSOT3D: Towards Generic 3D Single Object Tracking in the Wild." ArXiv (2024).
  [[paper](https://arxiv.org/abs/2412.02129)] 
  [[code](https://github.com/ailovejinx/GSOT3D)]

- **RGBS50 & SCANet:** Yunfeng Li, Bo Wang, Jiuran Sun, Xueyi Wu, Ye Li.<br />
  "RGB-Sonar Tracking Benchmark and Spatial Cross-Attention Transformer Tracker." TCSVT (2024).
  [[paper](https://arxiv.org/abs/2406.07189)] 
  [[code](https://github.com/LiYunfengLYF/RGBS50)]
  
- **ProtoTrack:** Lei Liu, Chenglong Li, Futian Wang, Longfeng Shen, and Jin Tang.<br />
  "Prototype-based Cross-Modal Object Tracking." ArXiv (2024).
  [[paper](https://arxiv.org/pdf/2312.14471)] 
  [[code](https://github.com/liulei970507/ProtoTrack)]  

- **MAFNet & CMOTB:** Lei Liu, Mengya Zhang, Cheng Li, Chenglong Li, and Jin Tang.<br />
  "Cross-Modal Object Tracking via Modality-Aware Fusion Network and A Large-Scale Dataset." TNNLS (2024).
  [[paper](https://ieeexplore.ieee.org/document/10545535)] 
  [[code](https://github.com/mmic-lcl/Datasets-and-benchmark-code)]

#### 2022
- **MArMOT & CMOTB:** Chenglong Li, Tianhao Zhu, Lei Liu, Xiaonan Si, Zilin Fan, Sulan Zhai.<br />
  "Cross-Modal Object Tracking: Modality-Aware Representations and A Unified Benchmark." AAAI (2022).
  [[arXiv](https://arxiv.org/abs/2111.04264)]
  [[paper](https://ojs.aaai.org/index.php/AAAI/article/view/20016)]
  [[code](https://github.com/mmic-lcl/source-code)]


## Awesome Repositories for MMOT
- [Awesome-MultiModal-Visual-Object-Tracking](https://github.com/Zhangyong-Tang/Awesome-MultiModal-Visual-Object-Tracking)
- [Awesome-Visual-Language-Tracking](https://github.com/Xuchen-Li/Awesome-Visual-Language-Tracking)
- [Vision-Language_Tracking_Paper_List](https://github.com/PeterBishop0/Vision-Language_Tracking_Paper_List)
- [VisEvent_SOT_Benchmark](https://github.com/wangxiao5791509/VisEvent_SOT_Benchmark)
- [RGBD-tracking-review](https://github.com/memoryunreal/RGBD-tracking-review)
- [Datasets-and-benchmark-code](https://github.com/mmic-lcl/Datasets-and-benchmark-code)
- [RGBT-Tracking-Results-Datasets-and-Methods](https://github.com/Zhangyong-Tang/RGBT-Tracking-Results-Datasets-and-Methods)
- [Unaligned_RGBT_Tracking](https://github.com/NOP1224/Unaligned_RGBT_Tracking)
- [Multimodal-Tracking-Survey](https://github.com/zhang-pengyu/Multimodal-Tracking-Survey)
- [Hyperspectral-object-tracking-paperlist](https://github.com/maynardsd/Hyperspectral-object-tracking-paperlist)


## License 
This project is released under the MIT license. Please see the [LICENSE](LICENSE) file for more information.
