#ifndef PLATFORM_SW_PROJECT_BERT_FUSIONS_H_
#define PLATFORM_SW_PROJECT_BERT_FUSIONS_H_

struct TfLiteRegistration;

namespace bert_fusion
{
    constexpr char kLayerNorm[] = "FusedLayerNormInt8";
    constexpr char kQkv[] = "FusedQkvInt8";
    constexpr char kAttention[] = "FusedAttentionSoftmaxInt8";
    // Whole encoder layer (QKV through the second LayerNorm) and the embedding
    // (GATHER, position ADD, LayerNorm). See bert_layer.cc.
    constexpr char kLayer[] = "BertLayerInt8";
    constexpr char kEmbed[] = "BertEmbedInt8";
    constexpr int kVersion = 1;
    constexpr int kWidth = 512;
    constexpr int kTokens = 125;
    constexpr int kHeads = 8;

    TfLiteRegistration RegisterLayerNorm();
    TfLiteRegistration RegisterQkv();
    TfLiteRegistration RegisterAttention();
    TfLiteRegistration RegisterLayer();
    TfLiteRegistration RegisterEmbed();
}

#endif
