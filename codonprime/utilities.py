"""
Author: Xiaoyu Zhao <xiz140@ucsd.edu>
Created on: 2025-11-21

Utility functions for CodonPrime.

This module provides general-purpose utilities for file I/O, logging,
correlation computation, GPU management, performance metrics, and visualization.
It supports model training, evaluation, and result management across CodonPrime workflows.
"""
import os
import shutil
import pickle
import string
import torch
import numpy as np
import scipy
from scipy.stats import gaussian_kde
import pandas as pd
from matplotlib import pyplot as plt

class ContModelScore:
    def __init__(self, best_epoch_indx, spearman_corr, pearson_corr):
        self.best_epoch_indx = best_epoch_indx
        self.spearman_corr = spearman_corr
        self.pearson_corr = pearson_corr
        self.spearman_lst = []
        self.pearson_lst = []

    def __repr__(self):
        desc = " best_epoch_indx:{}\n spearman_corr:{}\n pearson_corr:{}\n" \
               "".format(self.best_epoch_indx, self.spearman_corr, self.pearson_corr)
        return desc
        

def build_predictions_df(seq_ids, true_score, pred_score, y_ref_names, dset_names=None):
    seqid_inpseq_df = pd.DataFrame(seq_ids)
    seqid_inpseq_df.columns = ['seq_id']

    if dset_names is not None:
        seqid_inpseq_df['dataset_name'] = dset_names

    df_dict = {}

    # ----------------------------
    # true scores (if available)
    # ----------------------------
    if true_score is not None:
        true_score_arr = np.array(true_score)
        if len(true_score_arr.shape) == 1:  # (nsamples,)
            true_score_arr = true_score_arr.reshape(-1, 1)
        
        num_targets = true_score_arr.shape[-1]
        true_scores_dict = {}
        for i in range(num_targets):
            target_name = y_ref_names[i]
            true_scores_dict[f'true_{target_name}'] = true_score_arr[:, i]
        df_dict.update(true_scores_dict)

    # ----------------------------
    # predicted scores
    # ----------------------------
    pred_score_arr = np.array(pred_score)
    if len(pred_score_arr.shape) == 1:  # (nsamples,)
        pred_score_arr = pred_score_arr.reshape(-1, 1)

    num_targets = pred_score_arr.shape[-1]

    # ✅ Add this block here
    if not y_ref_names:
        y_ref_names = [f"target{i}" for i in range(num_targets)]

    assert num_targets in {1, 2, 3}, '# of predicted outcomes should be at max 3'

    pred_scores_dict = {}
    if num_targets > 1:
        for i in range(num_targets):
            target_name = y_ref_names[i]
            pred_scores_dict[f'pred_{target_name}'] = pred_score_arr[:, i]
    elif num_targets == 1:
        target_name = y_ref_names[0]
        pred_scores_dict[f'pred_{target_name}'] = pred_score_arr[:, 0]

    df_dict.update(pred_scores_dict)
    predictions_df = pd.concat([seqid_inpseq_df, pd.DataFrame(df_dict)], axis=1)

    if dset_names is not None:
        predictions_df.drop_duplicates(['seq_id', 'dataset_name'], inplace=True)

    return predictions_df


class ReaderWriter(object):
    """class for dumping, reading and logging data"""
    def __init__(self):
        pass

    @staticmethod
    def dump_data(data, file_name, mode="wb"):
        """dump data by pickling
           Args:
               data: data to be pickled
               file_name: file path where data will be dumped
               mode: specify writing options i.e. binary or unicode
        """
        with open(file_name, mode) as f:
            pickle.dump(data, f)

    @staticmethod
    def read_data(file_name, mode="rb"):
        """read dumped/pickled data
           Args:
               file_name: file path where data will be dumped
               mode: specify writing options i.e. binary or unicode
        """
        with open(file_name, mode) as f:
            data = pickle.load(f)
        return(data)

    @staticmethod
    def dump_tensor(data, file_name):
        """
        Dump a tensor using PyTorch's custom serialization. Enables re-loading the tensor on a specific gpu later.
        Args:
            data: Tensor
            file_name: file path where data will be dumped
        Returns:
        """
        torch.save(data, file_name)

    @staticmethod
    def read_tensor(file_name, device):
        """read dumped/pickled data
           Args:
               file_name: file path where data will be dumped
               device: the gpu to load the tensor on to
        """
        data = torch.load(file_name, map_location=device)
        return data

    @staticmethod
    def write_log(line, outfile, mode="a"):
        """write data to a file
           Args:
               line: string representing data to be written out
               outfile: file path where data will be written/logged
               mode: specify writing options i.e. append, write
        """
        with open(outfile, mode) as f:
            f.write(line)

    @staticmethod
    def read_log(file_name, mode="r"):
        """write data to a file
           Args:
               line: string representing data to be written out
               outfile: file path where data will be written/logged
               mode: specify writing options i.e. append, write
        """
        with open(file_name, mode) as f:
            for line in f:
                yield line

def dump_dict_content(dsettype_content_map, dsettypes, desc, wrk_dir):
    for dsettype in dsettypes:
        path = os.path.join(wrk_dir, '{}_{}.pkl'.format(desc, dsettype))
        obj = dsettype_content_map[dsettype]
        # If object has a .to_dict() method, use it
        if hasattr(obj, 'to_dict'):
            obj_to_save = obj.to_dict()
        else:
            obj_to_save = obj
        ReaderWriter.dump_data(obj_to_save, path)
        
def switch_layer_to_traineval_mode(model, target_layer, activate_train=True):
    """
    Target a layer and switch to train or eval mode
    """
    for child_name, child in model.named_children():
        if isinstance(child, target_layer):
            print(child_name, '=>', target_layer, 'is switching training mode to ', activate_train)
            if activate_train:
                child.train()
            else:
                child.eval()
            
        else:
            switch_layer_to_traineval_mode(child, target_layer, activate_train=activate_train)

def require_nonleaf_grad(v, tensor_name):
    v.retain_grad()
    v.register_hook(grad_track_hook(tensor_name))

##### utilities to retune trained model on another smaller set of experiments ####

def get_trainable_params(models):
    models_param = []
    for layer, layer_name in models:
        for params in layer.parameters():
            if params.requires_grad:
                models_param.extend(list(params))
    return models_param

def get_num_trainable_params(models):
    trainable_params_count = 0.
    for layer, layer_name in models:
        for param_name, params in layer.named_parameters():
            if params.requires_grad:
                num_params = params.numel()
                print(layer_name, param_name, num_params)
                trainable_params_count+= num_params
    return trainable_params_count

def freeze_layers(models, trainable_layernames):
    for layer, layer_name in models:
        for param_name, params in layer.named_parameters():
            if layer_name not in trainable_layernames:
                params.requires_grad = False
            print(layer_name, param_name, params.requires_grad)
        print()

def create_directory(folder_name, directory="current"):
    """create directory/folder (if it does not exist) and returns the path of the directory
       Args:
           folder_name: string representing the name of the folder to be created
       Keyword Arguments:
           directory: string representing the directory where to create the folder
                      if `current` then the folder will be created in the current directory
    """
    if directory == "current":
        path_current_dir = os.path.dirname(__file__)  # __file__ refers to utilities.py
    else:
        path_current_dir = directory
    path_new_dir = os.path.join(path_current_dir, folder_name)
    if not os.path.exists(path_new_dir):
        os.makedirs(path_new_dir)
    return(path_new_dir)


def get_device(to_gpu, index=0):
    is_cuda = torch.cuda.is_available()
    if(is_cuda and to_gpu):
        target_device = 'cuda:{}'.format(index)
    else:
        target_device = 'cpu'
    return torch.device(target_device)


def report_available_cuda_devices():
    if(torch.cuda.is_available()):
        n_gpu = torch.cuda.device_count()
        print('number of GPUs available:', n_gpu)
        for i in range(n_gpu):
            print("cuda:{}, name:{}".format(i, torch.cuda.get_device_name(i)))
            device = torch.device('cuda', i)
            get_cuda_device_stats(device)
            print()
    else:
        print("no GPU devices available!!")

def get_cuda_device_stats(device):
    print('total memory available:', torch.cuda.get_device_properties(device).total_memory/(1024**3), 'GB')
    print('total memory allocated on device:', torch.cuda.memory_allocated(device)/(1024**3), 'GB')
    print('max memory allocated on device:', torch.cuda.max_memory_allocated(device)/(1024**3), 'GB')
    print('total memory cached on device:', torch.cuda.memory_cached(device)/(1024**3), 'GB')
    print('max memory cached  on device:', torch.cuda.max_memory_cached(device)/(1024**3), 'GB')

    
def compute_spearman_corr(pred_score, ref_score):
    # return scipy.stats.kendalltau(pred_score, ref_score)
    return scipy.stats.spearmanr(pred_score, ref_score)

def compute_pearson_corr(pred_score, ref_score):
    # return scipy.stats.kendalltau(pred_score, ref_score)
    return scipy.stats.pearsonr(pred_score, ref_score)

def check_na(df):
    assert df.isna().any().sum() == 0
    
def perfmetric_report_cont(pred_score, ref_score, epoch_loss, epoch, outlog, target_names=None):
    """
    Args:
        pred_score: list, (nsamples,) or (nsamples, num_targets)
        ref_score: list, (nsamples,) or (nsamples, num_targets)
        target_names: optional list of names for each target
    """
    lsep = "\n"
    report = "Epoch: {}".format(epoch) + lsep

    pred_score_arr = np.array(pred_score)
    ref_score_arr = np.array(ref_score)

    if pred_score_arr.ndim > 1:
        num_targets = pred_score_arr.shape[-1]

        # Resolve names
        if target_names is None:
            names = [f"target_{i}" for i in range(num_targets)]
        else:
            names = list(target_names)
            if len(names) < num_targets:
                names += [f"target_{i}" for i in range(len(names), num_targets)]
            else:
                names = names[:num_targets]

        spear_lst, pear_lst = [], []

        for i in range(num_targets):
            spearman_corr, pvalue_spc = compute_spearman_corr(
                pred_score_arr[:, i], ref_score_arr[:, i]
            )
            pearson_corr, pvalue_prc = compute_pearson_corr(
                pred_score_arr[:, i], ref_score_arr[:, i]
            )
            spear_lst.append(spearman_corr)
            pear_lst.append(pearson_corr)

            tname = names[i]
            report += f"Spearman correlation score {tname}:{spearman_corr}   pvalue:{pvalue_spc}" + lsep
            report += f"Pearson correlation score {tname}:{pearson_corr}   pvalue:{pvalue_prc}" + lsep
            report += "-" * 15 + lsep

        spearman_corr = float(np.mean(spear_lst))
        pearson_corr = float(np.mean(pear_lst))
        modelscore = ContModelScore(epoch, spearman_corr, pearson_corr)
        modelscore.spearman_lst = spear_lst
        modelscore.pearson_lst = pear_lst

    else:
        spearman_corr, pvalue_spc = compute_spearman_corr(pred_score_arr, ref_score_arr)
        pearson_corr, pvalue_prc = compute_pearson_corr(pred_score_arr, ref_score_arr)
        report += f"Spearman correlation score:{spearman_corr}    pvalue:{pvalue_spc}" + lsep
        report += f"Pearson correlation score:{pearson_corr}    pvalue:{pvalue_prc}" + lsep
        modelscore = ContModelScore(epoch, spearman_corr, pearson_corr)
        modelscore.spearman_lst = [spearman_corr]
        modelscore.pearson_lst = [pearson_corr]

    report += f"epoch average batch loss:{epoch_loss}" + lsep
    report += "-" * 15 + lsep
    ReaderWriter.write_log(report, outlog)
    return modelscore

def plot_xy(x, y, xlabel, ylabel, legend, fname, wrk_dir):
    plt.figure(figsize=(9, 6))
    plt.plot(x, y, 'r')
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if legend:
        plt.legend([legend])
    plt.savefig(os.path.join(wrk_dir, os.path.join(fname + ".pdf")))
    plt.close()

def delete_directory(directory):
    if(os.path.isdir(directory)):
        shutil.rmtree(directory)
        

def plot_corr(y_pred, y_ref, model_name, dsettype, sort_pts_density=False, fig_size=(5,5),figdir=None):
    if sort_pts_density:
        xy = np.vstack([y_pred,y_ref])
        z = gaussian_kde(xy)(xy)
        # Sort the points by density, so that the densest points are plotted last
        idx = z.argsort()
        corr_x, corr_y, corr_z = y_pred[idx], y_ref[idx], z[idx]
    else:
        corr_z = 'blue'
    R = compute_spearman_corr(y_pred,y_ref)[0]
    r = compute_pearson_corr(y_pred, y_ref)[0]
    fig, ax = plt.subplots(1,1,figsize = fig_size,dpi=100)
    plt.rcParams['axes.linewidth'] = 1.5
    ax.scatter(y_ref,y_pred, c=corr_z, s=2, label = f'{model_name}:{dsettype} set', alpha=0.3)
#     ax.set_title(f'{model_name} - Correlation\n{dsettype} Data', fontsize=16)
    ax.set_ylabel('Predicted efficiency (%)', fontsize=14)
    ax.set_xlabel('Measured efficiency (%)', fontsize=14)
    m, b = np.polyfit(y_ref,y_pred, 1)
    ax.plot(y_ref, m*y_ref + b, color='black', alpha=0.6)
    ax.set_ylim(0,)
    ax.text(0.7,0.15, 'R = '+str(R)[:4]+'\nr = '+str(r)[:4], transform=ax.transAxes, fontsize=14,
            verticalalignment='top')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='best', fontsize=10)
    if figdir:
        figpth = os.path.join(figdir, f"corr_{model_name}_{dsettype}.png")
        fig.savefig(os.path.join(figpth),bbox_inches='tight')
        plt.close()

