from collections import defaultdict
import numpy as np
from tqdm.auto import tqdm
from torch.cuda.amp import autocast, GradScaler
from torch.nn import CrossEntropyLoss
import torch


class EarlyStopper:
    def __init__(self, patience=1, min_delta=0, by_loss=False):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.max_validation_acc = -np.inf

    def early_stop(self, validation_acc):
        if validation_acc > self.max_validation_acc:
            self.max_validation_acc = validation_acc
            self.counter = 0
        elif validation_acc < (self.max_validation_acc - self.min_delta):
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False


def get_device(model):
    """Get the device of the model."""
    return next(iter(model.parameters())).device
def train_logits(model, train_loader, test_loader, epochs=5, remap_class_idxs=None):
    optimizer = torch.optim.Adam(params=model.parameters(), lr=0.001)
    ne_iters = len(train_loader)
    # scheduler = lr_scheduler.LinearLR(optimizer, min_lr=.0000001, verbose=True, factor=np.sqrt(.1), cooldown=0.)
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1, end_factor=1e-7, total_iters=ne_iters)
    early_stopper = EarlyStopper(patience=epochs, min_delta=.0001)

    scaler = GradScaler()
    loss_fn = CrossEntropyLoss(reduction='mean')
    device = get_device(model)
    losses = []
    acc = 0.
    best_acc = 0.
    best_epoch = 0
    best_sd = None
    pbar = tqdm(range(epochs), desc=f'Training, prev acc: {acc}: ')
    for epoch in pbar:
        model = model.train()
        for i, (inputs, labels) in tqdm(enumerate(train_loader)):
            optimizer.zero_grad(set_to_none=True)
            with autocast():
                logits = model(inputs.to(device))
                if remap_class_idxs is not None:
                    remapped_labels = remap_class_idxs[labels].to(device)
                else:
                    remapped_labels = labels.to(device)

                loss = loss_fn(logits, remapped_labels)
                #print(f"loss:{loss}")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            #scheduler.step()
            losses.append(loss.item())

    #     acc = evaluate_logits(model, test_loader, remap_class_idxs=remap_class_idxs)
    #     if acc > best_acc:
    #         best_sd = model.state_dict()
    #         best_acc = acc
    #         best_epoch = epoch
    #
    #     if early_stopper.early_stop(acc):
    #         print(f'Stopping at Epoch: {epoch}. Best Accuracy {best_acc}, Achieved at Epoch {best_epoch}')
    #         break
    #     pbar.set_description(f'Training, prev acc: {acc}: ')
    # model.load_state_dict(best_sd)
    # acc = evaluate_logits(model, test_loader, remap_class_idxs=remap_class_idxs)
    # print('Acc at Best Model: {}'.format(acc))
    return model, best_acc


def evaluate_logits(model, test_loader, return_confusion=False, use_flip_aug=False, remap_class_idxs=None,
                    class_idxs=None, eval_mask=None):
    model.eval()
    correct = 0
    total = 0
    totals = defaultdict(lambda: 0)
    corrects = defaultdict(lambda: 0)
    loss_fn = CrossEntropyLoss()
    device = next(iter(model.parameters())).device
    total_loss = 0
    total_iter = len(test_loader)
    with torch.no_grad(), autocast():
        for _ in tqdm(test_loader, 'Evaluating classification model'):
            inputs, labels = _
            inputs = inputs.to(device)
            outputs = model(inputs)
            if use_flip_aug:
                outputs += model(torch.flip(inputs, (3,)))

            if eval_mask is not None:
                outputs[:, eval_mask == 0] = -torch.inf

            pred = outputs.argmax(dim=1)
            # pdb.set_trace()
            total += pred.shape[0]
            if remap_class_idxs is not None:
                remapped_labels = remap_class_idxs[labels].to(device)
            else:
                remapped_labels = labels.to(device)
            # pdb.set_trace()
            loss = loss_fn(outputs, remapped_labels)

            total_loss += loss
            for gt, p in zip(remapped_labels, pred):
                gt, p = gt.item(), p.item()
                totals[gt] += 1

                if gt == p:
                    correct += 1
                    corrects[gt] += 1

    num_classes = max(totals) + 1
    totals = [totals[i] for i in range(num_classes)]
    corrects = [corrects[i] for i in range(num_classes)]
    total_loss = total_loss / total_iter

    if return_confusion:
        return correct / sum(totals), list(map(lambda a: a[0] / a[1], zip(corrects, totals)))
    else:
        return correct / total
