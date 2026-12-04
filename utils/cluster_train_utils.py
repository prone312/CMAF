import numpy as np
import torch
import pickle 
from utils.utils import *
import os
from collections import OrderedDict

from argparse import Namespace
from lifelines.utils import concordance_index
from sksurv.metrics import concordance_index_censored

try:
    import torch_geometric
except ImportError:
    torch_geometric = None


def _is_geometric_batch(data):
    return torch_geometric is not None and isinstance(data, torch_geometric.data.Batch)


def train_loop_survival_cluster(epoch, model, loader, optimizer, n_classes, writer=None, loss_fn=None, reg_fn=None, lambda_reg=0., gc=16, VAE=None):   
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu") 
    model.train()
    train_loss_surv, train_loss = 0., 0.

    print('\n')
    all_risk_scores = []
    all_censorships = []
    all_event_times = []

    
    for batch_idx, (data_WSI, cluster_id, data_omic, label, event_time, c) in enumerate(loader):
        
        if _is_geometric_batch(data_WSI):
            if data_WSI.x.shape[0] > 150000:
                continue
        else:
            if data_WSI.shape[0] > 150000:
                continue

        p = float(batch_idx + epoch * len(loader)) / 30 / len(loader)
        alpha = 2. / (1. + np.exp(-10 * p)) - 1

        data_WSI, data_omic = data_WSI.to(device), data_omic.to(device)
        label = label.to(device)
        c = c.to(device)

        hazards, S, Y_hat, _, _ =  model(alpha, x_path=data_WSI, cluster_id=cluster_id, x_omic=data_omic) # return hazards, S, Y_hat, A_raw, results_dict
        
        loss = loss_fn(hazards=hazards, S=S, y=label, t=event_time, c=c)
        loss_value = loss.item()

        if reg_fn is None:
            loss_reg = 0.0
            loss_reg_value = 0.0
        else:
            loss_reg = reg_fn(model) * lambda_reg
            loss_reg_value = loss_reg.item() if torch.is_tensor(loss_reg) else float(loss_reg)

        risk = np.asarray(-torch.sum(S, dim=1).detach().cpu().numpy()).reshape(-1)
        all_risk_scores.append(risk)
        all_censorships.append(float(c.item()))
        all_event_times.append(float(np.asarray(event_time).reshape(-1)[0]))

        train_loss_surv += loss_value
        train_loss += loss_value + loss_reg_value

        if (batch_idx + 1) % 100 == 0:
            print('batch {}, loss: {:.4f}, label: {}, event_time: {:.4f}, risk: {:.4f}, bag_size: {}'.format(batch_idx, loss_value + loss_reg_value, label.item(), float(np.asarray(event_time).reshape(-1)[0]), float(risk[0]), data_WSI.size(0)))
        # backward pass
        loss = (loss + loss_reg) / gc
        loss.backward()

        if (batch_idx + 1) % gc == 0: 
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

    if len(loader) % gc != 0:
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    # calculate loss and error for epoch
    train_loss_surv /= len(loader)
    train_loss /= len(loader)

    if all_risk_scores:
        all_risk_scores = np.concatenate(all_risk_scores)
        all_censorships = np.asarray(all_censorships)
        all_event_times = np.asarray(all_event_times)
        c_index = concordance_index_censored((1-all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]
    else:
        c_index = float('nan')

    print('Epoch: {}, train_loss_surv: {:.4f}, train_loss: {:.4f}, train_c_index: {:.4f}'.format(epoch, train_loss_surv, train_loss, c_index))

    if writer:
        writer.add_scalar('train/loss_surv', train_loss_surv, epoch)
        writer.add_scalar('train/loss', train_loss, epoch)
        writer.add_scalar('train/c_index', c_index, epoch)

def validate_survival_cluster(cur, epoch, model, loader, n_classes, early_stopping=None, monitor_cindex=None, writer=None, loss_fn=None, reg_fn=None, lambda_reg=0., results_dir=None, VAE=None):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    # loader.dataset.update_mode(True)
    val_loss_surv, val_loss = 0., 0.
    all_risk_scores = []
    all_censorships = []
    all_event_times = []
    # model.alpha.requires_grad=True

    for batch_idx, (data_WSI, cluster_id, data_omic, label, event_time, c) in enumerate(loader):
        if _is_geometric_batch(data_WSI):
            if data_WSI.x.shape[0] > 150000:
                continue
        else:
            if data_WSI.shape[0] > 150000:
                continue
        data_WSI, data_omic = data_WSI.to(device), data_omic.to(device)
        label = label.to(device)
        c = c.to(device)

        with torch.no_grad():
            hazards, S, Y_hat, _, _ = model(0, x_path=data_WSI, cluster_id=cluster_id, x_omic=data_omic) # return hazards, S, Y_hat, A_raw, results_dict
            loss = loss_fn(hazards=hazards, S=S, y=label, t=event_time, c=c)
            loss_value = loss.item()
            if reg_fn is None:
                loss_reg_value = 0.0
            else:
                loss_reg = reg_fn(model) * lambda_reg
                loss_reg_value = loss_reg.item() if torch.is_tensor(loss_reg) else float(loss_reg)

        risk = np.asarray(-torch.sum(S, dim=1).detach().cpu().numpy()).reshape(-1)
        all_risk_scores.append(risk)
        all_censorships.append(float(c.item()))
        all_event_times.append(float(np.asarray(event_time).reshape(-1)[0]))

        val_loss_surv += loss_value
        val_loss += loss_value + loss_reg_value

    val_loss_surv /= len(loader)
    val_loss /= len(loader)

    if all_risk_scores:
        all_risk_scores = np.concatenate(all_risk_scores)
        all_censorships = np.asarray(all_censorships)
        all_event_times = np.asarray(all_event_times)
        c_index = concordance_index_censored((1-all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]
    else:
        c_index = float('nan')

    if writer:
        writer.add_scalar('val/loss_surv', val_loss_surv, epoch)
        writer.add_scalar('val/loss', val_loss, epoch)
        writer.add_scalar('val/c-index', c_index, epoch)

    if monitor_cindex is not None:
        assert results_dir
        monitor_cindex(c_index, model, ckpt_name=os.path.join(results_dir, "s_{}_best.pt".format(cur)))

    print('\nVal Set, val_loss_surv: {:.4f}, val_loss: {:.4f}, val c-index: {:.4f}'.format(val_loss_surv, val_loss, c_index))     

    if early_stopping:
        assert results_dir
        early_stopping(epoch, val_loss_surv, model, ckpt_name=os.path.join(results_dir, "s_{}_minloss_checkpoint.pt".format(cur)))
        
        if early_stopping.early_stop:
            print("Early stopping")
            return True

    # model.alpha.requires_grad=False
    return False


def summary_survival_cluster(model, loader, n_classes, VAE):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    test_loss = 0.

    all_risk_scores = []
    all_censorships = []
    all_event_times = []

    slide_ids = loader.dataset.slide_data['slide_id']
    patient_results = {}

    for batch_idx, (data_WSI, cluster_id, data_omic, label, event_time, c) in enumerate(loader):
        if _is_geometric_batch(data_WSI):
            if data_WSI.x.shape[0] > 150000:
                continue
        else:
            if data_WSI.shape[0] > 150000:
                continue
        data_WSI, data_omic = data_WSI.to(device), data_omic.to(device)
        label = label.to(device)
        c = c.to(device)

        slide_id = slide_ids.iloc[batch_idx]

        with torch.no_grad():
            hazards, survival, Y_hat, _, _ = model(0, x_path=data_WSI, cluster_id=cluster_id, x_omic=data_omic) # return hazards, S, Y_hat, A_raw, results_dict


        risk = float(np.asarray(-torch.sum(survival, dim=1).cpu().numpy()).reshape(-1)[0])
        event_time = float(np.asarray(event_time).reshape(-1)[0])
        c = float(c.item())
        all_risk_scores.append(risk)
        all_censorships.append(c)
        all_event_times.append(event_time)
        patient_results.update({slide_id: {'slide_id': np.array(slide_id), 'risk': risk, 'disc_label': label.item(), 'survival': event_time, 'censorship': c}})

    c_index = concordance_index_censored((1-np.asarray(all_censorships)).astype(bool), np.asarray(all_event_times), np.asarray(all_risk_scores), tied_tol=1e-08)[0]
    return patient_results, c_index
