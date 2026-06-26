import torch
import torch.nn as nn
import torch.nn.functional as F


class QFormer(nn.Module):

    def __init__(
        self,
        query_dim=1024,
        kv_dim=2048,
        num_heads=8,
    ):

        super().__init__()

        self.attn = nn.MultiheadAttention(
            embed_dim=query_dim,
            num_heads=num_heads,
            batch_first=True,
            kdim=kv_dim,
            vdim=kv_dim,
        )

    def forward(
        self,
        queries,
        kv,
    ):

        out, _ = self.attn(
            queries,
            kv,
            kv,
            need_weights=False,
        )

        return out


class TemporalGeometryForcing(
    nn.Module
):

    """
    action:
        B,32,1024

    vggt:
        B,8,1036,2048
    """

    def __init__(
        self,
        action_dim=1024,
        vggt_dim=2048,
        queries_per_frame=4,
        num_heads=8,
        scale_lambda=1.0,
    ):

        super().__init__()

        self.queries_per_frame = (
            queries_per_frame
        )

        self.scale_lambda = (
            scale_lambda
        )

        self.queries = nn.Parameter(
            torch.randn(
                1,
                queries_per_frame,
                action_dim,
            )
        )

        self.qformer = QFormer(
            query_dim=action_dim,
            kv_dim=vggt_dim,
            num_heads=num_heads,
        )

        self.scale_head = nn.Sequential(
            nn.Linear(
                action_dim,
                action_dim,
            ),
            nn.GELU(),
            nn.Linear(
                action_dim,
                action_dim,
            ),
        )

    def build_teacher(
        self,
        vggt_feat,
    ):

        """
        B,8,1036,2048
        →
        B,32,1024
        """

        B,T,N,D = (
            vggt_feat.shape
        )

        teacher = []

        for t in range(T):

            frame_feat = (
                vggt_feat[:,t]
            )

            q = self.queries.expand(
                B,
                -1,
                -1,
            )

            out = self.qformer(
                q,
                frame_feat,
            )

            teacher.append(out)

        teacher = torch.stack(
            teacher,
            dim=1,
        )

        teacher = teacher.reshape(
            B,
            T * self.queries_per_frame,
            -1,
        )

        return teacher

    def forward(
        self,
        action_feat,
        vggt_feat,
    ):

        teacher = self.build_teacher(
            vggt_feat,
        )

        teacher = teacher.detach()

        # ---------- angular ----------

        action_norm = F.normalize(
            action_feat,
            dim=-1,
        )

        teacher_norm = F.normalize(
            teacher,
            dim=-1,
        )

        angular_loss = (
            1
            - (
                action_norm
                * teacher_norm
            ).sum(-1)
        ).mean()

        # ---------- scale ----------

        pred = self.scale_head(
            action_norm
        )

        scale_loss = (
            F.mse_loss(
                pred,
                teacher,
            )
        )

        total_loss = (
            angular_loss
            + self.scale_lambda
            * scale_loss
        )

        return total_loss