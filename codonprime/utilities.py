import os
import shutil
import pickle
import string
import warnings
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


def build_predictions_df(seq_ids, true_score, pred_score, y_ref_names,
                         dset_names=None, *, target_outcome=None):
    """Build a prediction table from aligned sequence IDs and outcome arrays.

    For a single-outcome model, pass a single outcome name or use the
    keyword target_outcome to select the name from a longer target list.
    Extra names without an explicit target_outcome retain the legacy
    first-N naming convention, with a warning instead of silent ambiguity.
    """
    seq_ids = list(seq_ids)

    def as_matrix(scores, label):
        arr = np.asarray(scores)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.ndim != 2 or arr.shape[0] != len(seq_ids):
            raise ValueError(
                f"{label} must have one row per seq_id; got {arr.shape}."
            )
        return arr

    pred = as_matrix(pred_score, "pred_score")
    num_targets = pred.shape[1]
    if num_targets not in {1, 2, 3}:
        raise ValueError("Expected one to three predicted outcomes.")

    if isinstance(y_ref_names, str):
        names = [y_ref_names]
    elif y_ref_names is None:
        names = []
    else:
        names = list(y_ref_names)

    if target_outcome is not None:
        if num_targets != 1:
            raise ValueError("target_outcome is for single-outcome predictions.")
        if names and target_outcome not in names:
            raise ValueError(f"target_outcome {target_outcome!r} not in y_ref_names.")
        names = [target_outcome]
    elif not names:
        names = [f"target{i}" for i in range(num_targets)]
    elif len(names) < num_targets:
        raise ValueError("Not enough outcome names for prediction columns.")
    elif len(names) > num_targets:
        warnings.warn(
            "More outcome names than prediction columns. Using the first "
            "names for backward compatibility; pass target_outcome or the "
            "exact outcome names to avoid incorrect labels.",
            UserWarning,
            stacklevel=2,
        )
        names = names[:num_targets]

    if len(set(names)) != len(names):
        raise ValueError("Outcome names must be unique.")

    df_dict = {"seq_id": seq_ids}
    if dset_names is not None:
        dset_names = list(dset_names)
        if len(dset_names) != len(seq_ids):
            raise ValueError("dset_names must have one value per seq_id.")
        df_dict["dataset_name"] = dset_names

    if true_score is not None:
        true = as_matrix(true_score, "true_score")
        if true.shape != pred.shape:
            raise ValueError(
                f"True and predicted score shapes differ: {true.shape} vs {pred.shape}."
            )
        df_dict.update({f"true_{name}": true[:, i] for i, name in enumerate(names)})

    df_dict.update({f"pred_{name}": pred[:, i] for i, name in enumerate(names)})
    predictions_df = pd.DataFrame(df_dict)

    if dset_names is not None:
        predictions_df.drop_duplicates(["seq_id", "dataset_name"], inplace=True)

    return predictions_df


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

def grad_track_hook(tensor_name):
    def print_hook(grad):
        pass
        # print('grad for ', tensor_name, ' is computed with grad_shape:', grad.shape, ' and grad_nrom:', grad.norm())
        # print('*'*15)
    return print_hook

def require_nonleaf_grad(v, tensor_name):
    v.retain_grad()
    v.register_hook(grad_track_hook(tensor_name))

##### utilities to retune trained model on another smaller set of experiments ####

def get_trainable_params(models):
    models_param = []
    for layer, layer_name in models:
        for params in layer.parameters():
            if params.requires_grad:
                models_param.append(params)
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

def compute_harmonic_mean(a, b):
    if a==0 and b==0:
        return 0.
    return 2*a*b/(a+b)

def compute_spearman_corr(pred_score, ref_score):
    # return scipy.stats.kendalltau(pred_score, ref_score)
    return scipy.stats.spearmanr(pred_score, ref_score)

def compute_pearson_corr(pred_score, ref_score):
    # return scipy.stats.kendalltau(pred_score, ref_score)
    return scipy.stats.pearsonr(pred_score, ref_score)

def restrict_grad_(mparams, mode, limit):
    """clamp/clip a gradient in-place
    """
    if(mode == 'clip_norm'):
        __, maxl = limit
        torch.nn.utils.clip_grad_norm_(mparams, maxl, norm_type=2) # l2 norm clipping
    elif(mode == 'clamp'): # case of clamping
        minl, maxl = limit
        for param in mparams:
            if param.grad is not None:
                param.grad.data.clamp_(minl, maxl)
def check_na(df):
    assert df.isna().any().sum() == 0

def perfmetric_report_cont(pred_score, ref_score, epoch_loss, epoch, outlog, target_names=None):
    """
    Args:
        pred_score: list, (nsamples,) or (nsamples, num_targets)
        ref_score: list, (nsamples,) or (nsamples, num_targets)
    """
    lsep = "\n"
    report = "Epoch: {}".format(epoch) + lsep

    pred_score_arr = np.array(pred_score)
    ref_score_arr = np.array(ref_score)
    # print('pred_score_arr.shape:', pred_score_arr.shape)
    # print('ref_score_arr.shape:', ref_score_arr.shape)

    # (nsamples, distribution)
    if len(pred_score_arr.shape) > 1: # case of predicting distribution
        num_targets = pred_score_arr.shape[-1]
        if target_names is None:
            target_names = ['averageedited', 'averageunedited', 'averageindel']
        elif isinstance(target_names, str):
            target_names = [target_names]
        else:
            target_names = list(target_names)
        if len(target_names) < num_targets:
            target_names += [f'target_{i}' for i in range(len(target_names), num_targets)]
        spear_lst = []
        pear_lst = []
        for target_indx in range(num_targets):
            spearman_corr, pvalue_spc = compute_spearman_corr(pred_score_arr[:,target_indx], ref_score_arr[:,target_indx])
            pearson_corr, pvalue_prc = compute_pearson_corr(pred_score_arr[:,target_indx], ref_score_arr[:,target_indx])
            spear_lst.append(spearman_corr)
            pear_lst.append(pearson_corr)
            target_name = target_names[target_indx]
            report += f"Spearman correlation score {target_name}:{spearman_corr}   pvalue:{pvalue_spc}" + lsep
            report += f"Pearson correlation score {target_name}:{pearson_corr}   pvalue:{pvalue_prc}" + lsep
            report += "-"*15 + lsep
        # Preserve legacy aggregate: mean of the first and last outcomes.
        spearman_corr = np.mean(spear_lst[0:1]+spear_lst[-1:])
        pearson_corr = np.mean(pear_lst[0:1]+pear_lst[-1:])
        modelscore = ContModelScore(epoch, spearman_corr, pearson_corr)
        # TODO: clean this hack
        modelscore.spearman_lst = spear_lst
        modelscore.pearson_lst = pear_lst
    # (nsamples,)
    else:
        spearman_corr, pvalue_spc = compute_spearman_corr(pred_score_arr, ref_score_arr)
        pearson_corr, pvalue_prc = compute_pearson_corr(pred_score_arr, ref_score_arr)
        report += f"Spearman correlation score:{spearman_corr}    pvalue:{pvalue_spc}" + lsep
        report += f"Pearson correlation score:{pearson_corr}    pvalue:{pvalue_prc}" + lsep
        modelscore = ContModelScore(epoch, spearman_corr, pearson_corr)
        # TODO: clean this hack
        modelscore.spearman_lst = [spearman_corr]
        modelscore.pearson_lst = [pearson_corr]

    report += f"epoch average batch loss:{epoch_loss}" + lsep
    report += "-"*15 + lsep
    ReaderWriter.write_log(report, outlog)
    return modelscore

def perfmetric_report_cont_multitask(pred_score, ref_score, epoch_loss, epoch, outlog, prefix=None):
    """
    Multitask version of performance report. Adds optional prefix (e.g., 'nt', 'aa').

    Args:
        pred_score: list, (nsamples,)
        ref_score: list, (nsamples,)
        epoch_loss: float, average loss for the epoch
        epoch: int
        outlog: output log file handle
        prefix: str or None, task name to prepend in report
    """
    lsep = "\n"
    report = f"{prefix.upper() + ' - ' if prefix else ''}Epoch: {epoch}" + lsep

    pred_score_arr = np.array(pred_score)
    ref_score_arr = np.array(ref_score)

    spearman_corr, pvalue_spc = compute_spearman_corr(pred_score_arr, ref_score_arr)
    pearson_corr, pvalue_prc = compute_pearson_corr(pred_score_arr, ref_score_arr)

    report += f"{prefix + ' ' if prefix else ''}Spearman correlation score: {spearman_corr}    p-value: {pvalue_spc}" + lsep
    report += f"{prefix + ' ' if prefix else ''}Pearson correlation score: {pearson_corr}    p-value: {pvalue_prc}" + lsep
    report += f"{prefix + ' ' if prefix else ''}Epoch average batch loss: {epoch_loss}" + lsep
    report += "-" * 30 + lsep

    ReaderWriter.write_log(report, outlog)

    modelscore = ContModelScore(epoch, spearman_corr, pearson_corr)
    modelscore.spearman_lst = [spearman_corr]
    modelscore.pearson_lst = [pearson_corr]
    return modelscore


def perfmetric_report_cont_both(pred_score, ref_score, prior_mask, epoch_loss, epoch, outlog):
    """
    Args:
        pred_score: list, (nsamples, 64)
        ref_score: list, (nsamples, 64)
        prior_mask: list or tensor, (nsamples, 64), 1 for active codon, 0 for inactive
        epoch_loss: float
        epoch: int
        outlog: file handle
    """
    lsep = "\n"
    report = "Epoch: {}".format(epoch) + lsep

    pred_score_arr = np.array(pred_score)
    ref_score_arr = np.array(ref_score)
    prior_mask_arr = np.array(prior_mask)

    assert pred_score_arr.shape == ref_score_arr.shape == prior_mask_arr.shape, "Shapes must match!"

    # === Global correlation on masked positions
    pred_flat = pred_score_arr[prior_mask_arr == 1].flatten()
    ref_flat = ref_score_arr[prior_mask_arr == 1].flatten()

    spearman_global, pvalue_spc_global = compute_spearman_corr(pred_flat, ref_flat)
    pearson_global, pvalue_prc_global = compute_pearson_corr(pred_flat, ref_flat)

    report += f"Global Spearman correlation (masked): {spearman_global:.4f}    pvalue: {pvalue_spc_global}" + lsep
    report += f"Global Pearson correlation (masked):  {pearson_global:.4f}    pvalue: {pvalue_prc_global}" + lsep
    report += "-"*15 + lsep

    # === Per-codon correlation
    num_codons = pred_score_arr.shape[-1]
    spearman_per_codon = []
    pearson_per_codon = []

    for j in range(num_codons):
        codon_mask = prior_mask_arr[:, j] == 1
        if codon_mask.sum() > 0:
            sp, pval_sp = compute_spearman_corr(ref_score_arr[codon_mask, j], pred_score_arr[codon_mask, j])
            pe, pval_pe = compute_pearson_corr(ref_score_arr[codon_mask, j], pred_score_arr[codon_mask, j])
        else:
            sp, pe = np.nan, np.nan
        spearman_per_codon.append(sp)
        pearson_per_codon.append(pe)

    report += f"Mean Spearman per codon: {np.nanmean(spearman_per_codon):.4f}" + lsep
    report += f"Mean Pearson per codon:  {np.nanmean(pearson_per_codon):.4f}" + lsep
    report += "-"*15 + lsep

    # === Pack results
    modelscore = ContModelScore(epoch, spearman_global, pearson_global)
    modelscore.spearman_global_masked = spearman_global
    modelscore.pearson_global_masked = pearson_global
    modelscore.spearman_per_codon = spearman_per_codon
    modelscore.pearson_per_codon = pearson_per_codon

    report += f"Epoch average batch loss: {epoch_loss}" + lsep
    report += "-"*15 + lsep

    ReaderWriter.write_log(report, outlog)

    return modelscore


def compute_performance_multidata_from_df(df, dataset_names, target_names=['averageedited', 'averageunedited', 'averageindel']):
    # (nsamples, distribution)
    df = df.copy()
    # make sure there are no duplicates
    print('df.shape:', df.shape)
    df.drop_duplicates(['seq_id', 'dataset_name'], inplace=True)
    print('after deduplicating, df.shape:', df.shape)
    modelscores_lst = []

    lsep='\n'
    report=''
    for dname in dataset_names:
        cond = df['dataset_name'] == dname
        spear_lst = []
        pear_lst = []
        report += f"peformance of dataset_name:{dname}" + lsep
        for target_indx in range(len(target_names)):
            target_name = target_names[target_indx]
            pred_score_arr = df.loc[cond, f'pred_{target_name}'].values
            ref_score_arr = df.loc[cond, f'true_{target_name}'].values
            spearman_corr, pvalue_spc = compute_spearman_corr(pred_score_arr, ref_score_arr)
            pearson_corr, pvalue_prc = compute_pearson_corr(pred_score_arr, ref_score_arr)
            spear_lst.append(spearman_corr)
            pear_lst.append(pearson_corr)
            report += f"Spearman correlation score {target_name}:{spearman_corr}   pvalue:{pvalue_spc}" + lsep
            report += f"Pearson correlation score {target_name}:{pearson_corr}   pvalue:{pvalue_prc}" + lsep
            report += "-"*15 + lsep
        # compute overall correlation
        # spearman_corr = np.mean(spear_lst[0:1]+spear_lst[-1:])
        # pearson_corr = np.mean(pear_lst[0:1]+pear_lst[-1:])
        spearman_corr = np.mean(spear_lst[0:1])
        pearson_corr = np.mean(pear_lst[0:1])
        modelscore = ContModelScore(-1, spearman_corr, pearson_corr)
        # TODO: clean this hack
        modelscore.spearman_lst = spear_lst
        modelscore.pearson_lst = pear_lst
        modelscores_lst.append(modelscore)
    # create avarege modelscore across the datasets
    mean_spearmancorr = np.mean([modelscore.spearman_corr for modelscore in modelscores_lst])
    mean_pearsoncorr = np.mean([modelscore.pearson_corr for modelscore in modelscores_lst])
    avg_modelscore = ContModelScore(-1, mean_spearmancorr, mean_pearsoncorr)
    avg_modelscore.dataset_names = dataset_names
    avg_modelscore.modelscores_lst = modelscores_lst

    return avg_modelscore, report

def perfmetric_report_multidata_cont(pred_score, ref_score, dset_ids, seq_ids, epoch_loss, epoch, outlog):
    """
    Args:
        pred_score: list, (nsamples,) or (nsamples, num_targets)
        ref_score: list, (nsamples,) or (nsamples, num_targets)
    """
    lsep = "\n"
    report = "Epoch: {}".format(epoch) + lsep

    pred_score_arr = np.array(pred_score)
    ref_score_arr = np.array(ref_score)

    # print('pred_score_arr.shape:', pred_score_arr.shape)
    # print('ref_score_arr.shape:', ref_score_arr.shape)
    df = pd.DataFrame({'dataset_name':dset_ids,
                       'seq_id':seq_ids})
    print('__perfmetric_report_multidata_cont__')
    print('# of rows:', df.shape[0])

    dataset_names = df['dataset_name'].unique().tolist()

    # (nsamples, distribution)
    # TODO: just send the target_names as variable to the function as we are doing in :func:`compute_performance_multidata_from_df`
    if pred_score_arr.shape[-1]  == 3: # case of predicting distribution
        target_names = ['averageedited', 'averageunedited', 'averageindel']
    elif pred_score_arr.shape[-1]  == 2:
        target_names = ['averageedited', 'averageunedited']
    else:
        target_names = ['averageedited']

    # print('target_names:', target_names)

    for target_index, target_name in enumerate(target_names):
        df[f'pred_{target_name}'] = pred_score_arr[:,target_index]
        df[f'ref_{target_name}'] = ref_score_arr[:,target_index]

    df.drop_duplicates(['seq_id', 'dataset_name'], inplace=True)
    print('updated # of rows:', df.shape[0])

    modelscores_lst = []

    for dname in dataset_names:
        cond = df['dataset_name'] == dname
        spear_lst = []
        pear_lst = []
        report += f"peformance of dataset_name:{dname}" + lsep
        for target_indx in range(len(target_names)):
            target_name = target_names[target_indx]
            pred_score_arr = df.loc[cond, f'pred_{target_name}'].values
            ref_score_arr = df.loc[cond, f'ref_{target_name}'].values
            spearman_corr, pvalue_spc = compute_spearman_corr(pred_score_arr, ref_score_arr)
            pearson_corr, pvalue_prc = compute_pearson_corr(pred_score_arr, ref_score_arr)
            spear_lst.append(spearman_corr)
            pear_lst.append(pearson_corr)
            report += f"Spearman correlation score {target_name}:{spearman_corr}   pvalue:{pvalue_spc}" + lsep
            report += f"Pearson correlation score {target_name}:{pearson_corr}   pvalue:{pvalue_prc}" + lsep
            report += "-"*15 + lsep
        # compute overall correlation
        # spearman_corr = np.mean(spear_lst[0:1]+spear_lst[-1:])
        # pearson_corr = np.mean(pear_lst[0:1]+pear_lst[-1:])
        spearman_corr = np.mean(spear_lst[0:1])
        pearson_corr = np.mean(pear_lst[0:1])
        modelscore = ContModelScore(epoch, spearman_corr, pearson_corr)
        # TODO: clean this hack
        modelscore.spearman_lst = spear_lst
        modelscore.pearson_lst = pear_lst
        modelscores_lst.append(modelscore)
    # create avarege modelscore across the datasets
    mean_spearmancorr = np.mean([modelscore.spearman_corr for modelscore in modelscores_lst])
    mean_pearsoncorr = np.mean([modelscore.pearson_corr for modelscore in modelscores_lst])
    avg_modelscore = ContModelScore(epoch, mean_spearmancorr, mean_pearsoncorr)
    avg_modelscore.dataset_names = dataset_names
    avg_modelscore.modelscores_lst = modelscores_lst

    report += f"epoch average batch loss:{epoch_loss}" + lsep
    report += "-"*15 + lsep
    ReaderWriter.write_log(report, outlog)
    return avg_modelscore

def plot_loss(epoch_loss_avgbatch, wrk_dir):
    dsettypes = epoch_loss_avgbatch.keys()
    for dsettype in dsettypes:
        plt.figure(figsize=(9, 6))
        plt.plot(epoch_loss_avgbatch[dsettype], 'r')
        plt.xlabel("number of epochs")
        plt.ylabel("negative loglikelihood cost")
        plt.legend(['epoch batch average loss'])
        plt.savefig(os.path.join(wrk_dir, os.path.join(dsettype + ".pdf")))
        plt.close()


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

def transform_genseq_upper(df, columns):
    for colname in columns:
        df[colname] = df[colname].str.upper()
    return df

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
