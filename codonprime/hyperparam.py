import os
import itertools
import numpy as np
import torch
from torch import nn
from .utilities import ReaderWriter


class RNNHyperparamConfig:
    def __init__(self, 
                 embed_dim, 
                 z_dim,
                 num_hidden_layers, 
                 bidirection, 
                 p_dropout,     
                 rnn_class,
                 nonlin_func, 
                 l2_reg, 
                 batch_size,
                num_epochs):

        self.embed_dim = embed_dim
        self.z_dim = z_dim
        self.num_hidden_layers = num_hidden_layers
        self.bidirection = bidirection
        self.p_dropout = p_dropout
        self.rnn_class = rnn_class
        self.nonlin_func = nonlin_func
        self.l2_reg = l2_reg
        self.batch_size = batch_size
        self.num_epochs = num_epochs


    def __repr__(self):
        desc = f" embed_dim:{self.embed_dim}\n z_dim:{self.z_dim}\n" \
               f" num_hidden_layers:{self.num_hidden_layers}\n " \
              f"  bidirection:{self.bidirection}\n " \
               f" p_dropout:{self.p_dropout} \n rnn_class:{self.rnn_class} \n nonlin_func:{self.nonlin_func} \n " \
               f" l2_reg:{self.l2_reg} \n batch_size:{self.batch_size} \n num_epochs: {self.num_epochs}"
        return desc


class TransformerHyperparamConfig:
    def __init__(self, embed_dim, z_dim, num_hidden_layers, p_dropout, num_heads, ff_dim, nonlin_func, l2_reg, batch_size, num_epochs):
        self.embed_dim = embed_dim
        self.z_dim = z_dim
        self.num_hidden_layers = num_hidden_layers
        self.p_dropout = p_dropout
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.nonlin_func = nonlin_func
        self.l2_reg = l2_reg
        self.batch_size = batch_size
        self.num_epochs = num_epochs


def get_saved_config(config_dir):
    options = ReaderWriter.read_data(os.path.join(config_dir, 'exp_options.pkl'))
    mconfig = ReaderWriter.read_data(os.path.join(config_dir, 'mconfig.pkl'))
    return mconfig, options




