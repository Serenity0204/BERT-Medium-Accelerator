# BERT graph rewriter

離線工具讀入原始 `bert_medium_int8.tflite`，用 `UnPackModel()` 取得 operator 和 tensor 表，再輸出 `bert_all_fusions.tflite`。Operator 的輸入和輸出都是 tensor ID，rewriter 用這些 ID 辨認接線並接回融合後的節點。 [讀取模型](rewrite_bert_graph.cc#L309)

## 辨認融合群組

`fuse_bert()` 逐一掃描 graph，辨認三種模式。 [主流程](rewrite_bert_graph.cc#L256)

| Fusion | 比對方式 |
| --- | --- |
| LayerNorm | 找連續的 `MEAN → SQUARED_DIFFERENCE → MEAN → ADD → RSQRT → MUL → MUL → MUL → SUB → ADD`，再確認每個節點的 tensor 接線符合這個 LayerNorm 模式。 |
| Attention Softmax | 找接在 `BATCH_MATMUL` 後面的 `MUL → ADD → ADD → SOFTMAX`，確認每一步吃到前一步的輸出。融合從 `MUL` 開始，前面的 `BATCH_MATMUL` 仍是獨立節點。 |
| QKV | 找輸入和輸出為 `[1, 125, 512]`、具有常數 weight 和 bias 的投影 FC，依輸入 tensor ID 分組。同一個輸入剛好有三個符合條件的 FC，就合成一組。這三個 FC 可以隔著其他 OP。 |

`first` 是掃描到的候選位置，`kMean` 和 `kSquaredDiff` 是群組內的相對位置。例如 `connects(graph, first + kMean, first + kSquaredDiff, 1)` 會比較 `MEAN` 的輸出 ID 和 `SQUARED_DIFFERENCE` 的第二個輸入 ID。LayerNorm 和 Softmax 的中間 tensor 若被群組外的 OP 使用，或本身就是模型輸出，matcher 就會跳過那一組。 [比對邏輯](rewrite_bert_graph.cc#L80)

## 改寫並輸出

1. **建立 custom OP，沿用群組原有的對外接線。** 例如 QKV 的新節點接一份共用 activation、三組 weight 和 bias，並保留原本的三個輸出，讓後面的 OP 繼續各自讀 Q、K、V。 [QKV 替換](rewrite_bert_graph.cc#L178)
2. **保存量化參數，清空舊節點。** LayerNorm 和 Softmax 先把中間 tensor 的 scale 和 zero point 存進 custom OP 的 `options`，執行時才能照原本的 INT8 步驟運算。掃描期間先把刪除的項目設成空值，後續索引就不會移動。 [保存量化參數](rewrite_bert_graph.cc#L41)
3. **重編 tensor ID，寫出模型。** `compact_graph()` 一次移除空位，建立舊 ID 到新 ID 的對照表，更新模型輸入輸出及各 OP 的 tensor 引用。`Model::Pack()` 再把 graph 寫回 `.tflite`。 [整理 graph](rewrite_bert_graph.cc#L228) · [寫出模型](rewrite_bert_graph.cc#L345)

原始模型從 **358 個 OP 降到 165 個**，輸出與已上板測試的 B4 逐 byte 一致。另用在 graph 開頭插入一個 OP 的版本驗證，後續 OP 編號位移後，三種融合仍會套用。
