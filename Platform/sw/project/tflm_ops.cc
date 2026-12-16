#include "tflm_ops.h"

#include "bert_fusions.h"

void tflm_register_project_ops(ProjectOpResolver* resolver)
{
    resolver->AddAdd();
    resolver->AddBatchMatMul();
    resolver->AddCast();
    resolver->AddDequantize();
    resolver->AddFullyConnected();
    resolver->AddGather();
    resolver->AddMean();
    resolver->AddMul();
    resolver->AddQuantize();
    resolver->AddReshape();
    resolver->AddRsqrt();
    resolver->AddSoftmax();
    resolver->AddSquaredDifference();
    resolver->AddStridedSlice();
    resolver->AddSub();
    resolver->AddTanh();
    resolver->AddTranspose();
    resolver->AddRelu();

    auto layer_norm = bert_fusion::RegisterLayerNorm();
    auto qkv = bert_fusion::RegisterQkv();
    auto attention = bert_fusion::RegisterAttention();
    resolver->AddCustom(bert_fusion::kLayerNorm, &layer_norm);
    resolver->AddCustom(bert_fusion::kQkv, &qkv);
    resolver->AddCustom(bert_fusion::kAttention, &attention);
    auto layer = bert_fusion::RegisterLayer();
    auto embed = bert_fusion::RegisterEmbed();
    resolver->AddCustom(bert_fusion::kLayer, &layer);
    resolver->AddCustom(bert_fusion::kEmbed, &embed);
}