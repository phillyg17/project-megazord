"""Frozen Gemma E4B adapters. FP32 trainable parameters, BF16 forward activations."""
import mlx.core as mx
import mlx.nn as nn

COUNTS={'C0':11812864,'A1':11970560,'A2':11801600}
WIDTH=2560

def weight(dim,out):
    return mx.random.uniform(low=-dim**-.5,high=dim**-.5,shape=(dim,out))

def mul(x,w):
    return x@w.astype(x.dtype)

class LowRank(nn.Module):
    def __init__(self,linear):
        super().__init__()
        self.original=linear
        out,dim=linear.weight.shape
        self.left=weight(dim,16)
        self.output=mx.zeros((16,out))

    def __call__(self,x):
        return self.original(x)+mul(mul(x,self.left),self.output)

class Depth(nn.Module):
    def __init__(self):
        super().__init__()
        self.router=mx.zeros((WIDTH,14))
        self.down=weight(WIDTH,160)
        self.output=mx.zeros((160,WIDTH))

    def __call__(self,x,early):
        scores=mx.softmax(mul(x,self.router),axis=-1,precise=True)
        mixed=(scores[...,None,:]@early).squeeze(-2)
        return mul(mul(mixed,self.down),self.output)

class Specialist(nn.Module):
    def __init__(self):
        super().__init__()
        self.router=mx.zeros((WIDTH,1))
        self.gate=weight(WIDTH,768)
        self.up=weight(WIDTH,768)
        self.output=mx.zeros((768,WIDTH))

    def __call__(self,x):
        branch=nn.silu(mul(x,self.gate))*mul(x,self.up)
        return mx.sigmoid(mul(x,self.router))*mul(branch,self.output)

class History:
    """One serial forward only. Clear references before returning layer 27."""
    def __init__(self):
        self.early=[]

class Residual(nn.Module):
    def __init__(self,block,index,history):
        super().__init__()
        self.original=block
        self.layer_type=block.layer_type
        self.index=index
        self.history=history
        if history is None:
            self.branch=Specialist()
        elif index>=14:
            self.branch=Depth()

    def __call__(self,*args,**kwargs):
        x,kv,offset=self.original(*args,**kwargs)
        if self.history is None:
            x=x+self.branch(x)
        elif self.index<14:
            if self.index==0:
                self.history.early=[]
            self.history.early.append(x)
            if self.index==13:
                self.history.early=mx.stack(self.history.early,axis=-2)
        else:
            x=x+self.branch(x,self.history.early)
            if self.index==27:
                self.history.early=[]
        return x,kv,offset

def attach(model,arm):
    assert arm in COUNTS and len(model.layers)==42
    model.freeze()
    history=History() if arm=='A1' else None
    for i,layer in enumerate(model.layers):
        if arm=='C0' and 14<=i<=27:
            for module,keys in [(layer.self_attn,['q_proj','o_proj']+(['k_proj','v_proj'] if i<24 else [])),
                                (layer.mlp,['gate_proj','up_proj','down_proj'])]:
                for key in keys:
                    setattr(module,key,LowRank(getattr(module,key)))
        elif (arm=='A1' and i<=27) or (arm=='A2' and i in (16,24)):
            model.layers[i]=Residual(layer,i,history)
    return model
