from model import TGAT,TGN,GraphMixer,CTAN,BP_MoE
from model_train import Model_Trainer,TGN_Trainer,CTAN_Trainer

"""
<< 공통 하이퍼 파라미터 >>
node_dim: 171
edge_dim: 172
time_dim: 100
latent_dim: 172
embed_dim: 172

<< 공통 모델 관련 파라미터 >>
n_layer: 1
n_head: 2
n_neighbor: 10

<< 공통 모델 학습 관련 파라미터 >>
epoch (max_epoch): 100
seed: 1, 2, 3
learning_rate: 0.0001, 0.0005
drop_out: 0.1

<< 모델별 하이퍼 파라미터 >>
TGAT 
- neighbor_sampling: last

TGN
- mem_dim: 171 (=node_dim)
- msg_dim: 100
- msg_fn: mlp
- aggr_fn: last
- memory_updater: GRU

GraphMixer 
- n_last_event: 50
- node_ft는 one-hot vec로 처리한다.

CTAN
- gamma
-epsilon

"""

MODEL_REGISTRY={
    "BP_MoE":BP_MoE,
    "TGAT":TGAT,
    "TGN":TGN,
    "GraphMixer":GraphMixer,
    "CTAN":CTAN
}

TRAINER_REGISTRY={
    "BP_MoE":Model_Trainer,
    "TGAT":Model_Trainer,
    "TGN":TGN_Trainer,
    "GraphMixer":Model_Trainer,
    "CTAN":CTAN_Trainer
}

COMMON_MODEL_CONFIG={
    "time_dim":100,
    "latent_dim":172,
    "embed_dim":172,
    "n_layer":1,
    "n_neighbor":10,
    "n_head":2
}

SPECIFIC_MODEL_CONFIG={
    "BP_MoE":{
        "n_last_event":10,
        "n_spatial":2,
        "n_recent":2,
        "top_k":3,
        "aux_weight":0.4
    },
    "TGAT":{},
    "TGN":{
        "msg_dim":100,
        "aggr_fn":"last",
        "msg_fn":"mlp"
    },
    "GraphMixer":{
        "n_last_event":50,
    },
    "CTAN":{}
}

# 모델 생성자별 허용 파라미터
MODEL_PARAM={
    "BP_MoE":(
        "node_dim","edge_dim","time_dim","latent_dim","embed_dim",
        "n_neighbor","n_head","n_last_event","n_spatial","n_recent","top_k","aux_weight"
    ),
    "TGAT":(
        "node_dim","edge_dim","time_dim",
        "latent_dim","embed_dim",
        "n_layer","n_neighbor","n_head"
    ),
    "TGN":(
        "node_dim","edge_dim","time_dim",
        "latent_dim","embed_dim",
        "n_layer","n_neighbor","n_head",
        "msg_dim",
        "aggr_fn","msg_fn"
    ),
    "GraphMixer":(
        "node_dim","edge_dim","time_dim",
        "latent_dim","embed_dim", 
        "n_last_event"
    ),
    "CTAN":(
        "node_dim","edge_dim","time_dim","latent_dim",
        "n_layer","n_neighbor","n_head"
    ),
}

TRAIN_CONFIG={
    "optimizer":"adam",
    "epoch":100,
    "early_stop":True,
    "patience":10
}
