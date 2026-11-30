import torch
import torch.nn as nn
from graph import GNN_Graph
from module import MLP,TimeEncoder,GraphMixer_MLPMixerBlock,GraphMixer_Module,Last_State

class GraphMixer(nn.Module):
    def __init__(self,
            node_dim:int,
            edge_dim:int,
            time_dim:int,
            latent_dim:int,
            embed_dim:int,
            n_last_event:int
        ):
        super().__init__()
        self.node_dim=node_dim
        self.edge_dim=edge_dim
        self.time_dim=time_dim
        self.latent_dim=latent_dim
        self.embed_dim=embed_dim
        self.n_last_event=n_last_event

        # time encoder
        self.time_encoder=TimeEncoder(
            time_dim=time_dim,
            parameter_requires_grad=False
        )

        # MLP-Mixer
        self.link_encoder=nn.Linear(edge_dim+time_dim,embed_dim)
        self.mlp_mixer=GraphMixer_MLPMixerBlock(
            n_token=n_last_event,
            embed_dim=embed_dim
        )
        self.link_norm=nn.LayerNorm(embed_dim)
        self.link_output=nn.Linear(embed_dim,embed_dim)

        # decoder
        self.decoder=MLP(
            input_dim=embed_dim+node_dim,
            latent_dim=latent_dim,
            output_dim=1
        )

    def set_graph(self,graph:GNN_Graph):
        self.graph=graph
        self.n_node=graph.n_node
        self.module=GraphMixer_Module(n_last_event=self.n_last_event)
        self.module.set_graph(graph=graph)
        self.last_state=Last_State(n_node=self.n_node)

    def embedding(self,
            tar:torch.Tensor,
            tar_t:torch.Tensor
        ):
        """
        Return:
            src_vec, dst_vec: [B,embed_dim+node_dim]
        """
        history=self.graph.get_temporal_neighbor(
            tar=tar,
            tar_t=tar_t,
            n_neighbor=self.n_last_event,
            include_current=True # 현재 시각 이력까지 포함
        )

        # 엣지 특성, 시간 차이, 패딩 마스크는 같은 이력에서 가져온다.
        edge_ids=history["neighbor_edge"].to(self.graph.edge_ft.device)
        edge_vec=self.graph.edge_ft[edge_ids].to(tar.device)
        time_vec=self.time_encoder(history["neighbor_ts"].unsqueeze(-1))
        link_vec=self.link_encoder(torch.cat((edge_vec,time_vec),dim=-1))

        # projection bias와 time encoding을 포함해 패딩 토큰 전체를 0으로 만든다.
        link_vec=link_vec.masked_fill(~history["neighbor_mask"].unsqueeze(-1),0)

        # 최신 이벤트부터 배치하고, 패딩은 뒤쪽에 둔다.
        link_vec=link_vec.flip(dims=[1])

        link_vec=self.mlp_mixer(link_vec)
        link_vec=self.link_output(self.link_norm(link_vec).mean(dim=1))
        node_vec=self.module.get_encoded_node_vec(tar=tar,tar_t=tar_t)
        encoded_tar_vec=torch.cat((link_vec,node_vec),dim=-1)
        return encoded_tar_vec

    def forward(self,
            dst:torch.Tensor,
            event_t:torch.Tensor
        ):
        ### embedding
        embedded_vec=self.embedding(
            tar=dst,
            tar_t=event_t
        )

        ### decode 
        pred_logit=self.decoder(embedded_vec) # [B,1]
        return pred_logit.squeeze(-1) # [B,]