import torch
import torch.nn as nn
from graph import GNN_Graph
from module import MLP,TimeEncoder,TGATEmbedding,Last_State

class TGAT(nn.Module):
    def __init__(self,
            node_dim:int,
            edge_dim:int,
            time_dim:int,
            latent_dim:int,
            embed_dim:int,
            n_layer:int,
            n_neighbor:int,
            n_head:int
        ):
        super().__init__()
        self.node_dim=node_dim
        self.edge_dim=edge_dim
        self.latent_dim=latent_dim
        self.embed_dim=embed_dim
        self.n_layer=n_layer
        self.n_neighbor=n_neighbor
        self.n_head=n_head

        # time encoder
        self.time_dim=time_dim
        self.time_encoder=TimeEncoder(time_dim=time_dim)

        # encoder
        self.encoder=TGATEmbedding(
            node_dim=node_dim,
            edge_dim=edge_dim,
            latent_dim=latent_dim,
            embed_dim=embed_dim,
            time_dim=time_dim,
            time_encoder=self.time_encoder,
            n_neighbor=n_neighbor,
            n_layer=n_layer,
            n_head=n_head
        )

        # decoder
        self.decoder=MLP(
            input_dim=embed_dim,
            latent_dim=latent_dim,
            output_dim=1
        )

    def set_graph(self,graph:GNN_Graph):
        self.graph=graph
        self.n_node=graph.n_node
        self.encoder.set_graph(graph=graph)
        self.last_state=Last_State(n_node=self.n_node)

    def forward(self,
            dst:torch.Tensor,
            event_t:torch.Tensor
        ):
        ### embedding
        embedded_tar_vec=self.encoder.embedding(
            tar=dst,
            tar_t=event_t,
            n_layer=self.n_layer
        )

        ### decode 
        pred_logit=self.decoder(embedded_tar_vec) # [B,1]
        return pred_logit.squeeze(-1) # [B,]