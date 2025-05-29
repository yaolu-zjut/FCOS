# FCOS: A Two-Stage Recoverable Model Pruning Framework for Automatic Modulation Recognition
This is official code of paper "FCOS:A Two-Stage Recoverable Model Pruning Framework for Automatic Modulation Recognition". 

> **Abstract:**  With the rapid development of wireless communications and the growing complexity of digital modulation schemes, traditional manual modulation recognition methods struggle to extract reliable signal features and meet real-time requirements in modern scenarios. Recently, deep learning based Automatic Modulation Recognition (AMR) approaches have greatly improved classification accuracy. However, their large model sizes and high computational demands hinder deployment on resource-constrained devices. Model pruning provides a general approach to reduce model complexity, but existing weight, channel, and layer pruning techniques each present a trade-off between compression rate, hardware acceleration, and accuracy preservation. To this end, in this paper, we introduce FCOS, a novel Fine-to-Coarse two-Stage pruning framework that combines channel-level pruning with layer-level collapse diagnosis to achieve extreme compression, high performance and efficient inference. In the first stage of FCOS, hierarchical clustering and parameter fusion are applied to channel weights to achieve channel-level pruning. Then a Layer Collapse Diagnosis (LaCD) module uses linear probing to identify layer collapse and removes the collapsed layers due to high channel compression ratio. Experiments on multiple AMR benchmarks demonstrate that FCOS outperforms existing channel and layer pruning methods. Specifically, FCOS achieves 95.51% FLOPs reduction and 95.31% parameter reduction while still maintaining performance close to the original ResNet56, with only a 0.46% drop in accuracy on Sig2019-12.


## Setup

Install packages in the `requirements.txt`.

## Train models on original dataset

The following command will train CNN1D models on RML2016.10a.
```bash
python train.py --model SigNet50 --train_what model --num_epochs 50 --dataset all_radio128
```
*  `--model` :select different models , such as CNN1D, ResNet56, SigNet50, et.\
   `--train_what` :Choose between training model or pruned_model.\
   `--num_epochs` : Training epochs.\
   `--dataset`: select dataset.

## Channel pruning of the original model and Finetune
Execute the following commands to generate the channel-pruned model.

```bash
python pruning_merge.py --model CNN1D --pruned_model CNN1D_pruned --PR 0.5 --dataset all_radio128
```
* `--model` :select different models , such as CNN1D, ResNet56, SigNet50, et. \
  `--pruned_model` :select different pruned_models , such as pruned_CNN1D, pruned_ResNet56, pruned_SigNet50, et. \
  `--PR`: set the pruning rate.\
  `--dataset`: select dataset.

Execute the following commands to finetune the channel-pruned model.
```bash
python train.py --model CNN1D --pruned_model CNN1D_pruned --train_what pruned_model --PR 0.5 --num_epochs 20 --dataset all_radio128
```
* `--model` :select different models , such as CNN1D, ResNet56, SigNet50, et. \
  `--pruned_model` :select different pruned_models , such as pruned_CNN1D, pruned_ResNet56, pruned_SigNet50, et. \
  `--train_what` :Choose between training model or pruned_model.\
  `--PR`: set the pruning rate.\
  `--num_epochs` : Training epochs.\
  `--dataset`: select dataset.
* 
## Layer pruning after Channel pruning and Finetune
Execute the following commands to evaluate layer performance.
```bash
python lnear_probe.py --model CNN1D --pruned_model CNN1D_pruned --train_what pruned_model --PR 0.5 --num_epochs 20 --pruned_model_weight ./pruned_model/CNN1D_pruned_0.5_trained_acc0.5757.pth
```
The rest are the same as above
* `--pruned_model_weight` :model weights that need to be loaded.

Execute the following commands to perform layer deletion operation and finetune.
```bash
python  delete_layer.py --model CNN1D --pruned_model CNN1D_pruned --train_what pruned_model --PR 0.5 --num_epochs 80 --pruned_model_weight ./pruned_model/all_radio128/CNN1D_pruned_0.5_trained_acc0.5641_all_radio128_adv.pth --dataset all_radio128  --rest_layer 4
```
* `--rest_layer` :The remaining layers of the model .



