"""Formula/gradient/architecture checks, no query data or inference."""
import argparse
import json
import torch
from model import selected_mean, structural_loss, acquisition_loss, Space
from run import common_module


def main():
    p=argparse.ArgumentParser();p.add_argument('--assets',required=True);args=p.parse_args()
    torch.set_num_threads(2);torch.manual_seed(0);checks=0
    x=torch.tensor([1.,3.],requires_grad=True)
    zero=selected_mean(x,torch.zeros(2,dtype=torch.bool));zero.backward()
    assert zero==0 and torch.equal(x.grad,torch.zeros(2));checks+=1
    t=torch.tensor([1.,4.,2.]);so=torch.tensor([.5,1.,1.],requires_grad=True)
    sw=torch.tensor([.9,3.,1.1],requires_grad=True);ss=torch.tensor([.8,3.5,1.2],requires_grad=True)
    criterion=torch.tensor([.2,2.,3.])
    loss,stats,fo=structural_loss(t,so,sw,ss,criterion,True)
    mw=(t-sw.detach()).square()<criterion;ms=(t-ss.detach()).square()<criterion
    expected=fo[fo>criterion].mean()
    expected+=((so.detach()-sw).square()[mw]).mean()
    expected+=((so.detach()-ss).square()[ms]).mean()
    expected+=((sw-ss).square()[mw&ms]).mean()
    assert torch.allclose(loss,expected);checks+=1
    # Exact residual-transport identity, gradient only to augmented student.
    tv=t+torch.tensor([.1,.2,-.1]);sv=torch.tensor([1.,3.4,1.7],requires_grad=True)
    rtc,gate=acquisition_loss('rtc',t,so,tv,sv,torch.ones(3)*100)
    target=so.detach()+tv-t
    assert torch.allclose(rtc,((sv-target)**2).mean());checks+=1
    rtc.backward();assert so.grad is None and sv.grad is not None;checks+=1
    # r0=0 => RTC exactly ordinary same-view KD, including identical gate.
    a,_=acquisition_loss('rtc',t,t.clone(),tv,sv,torch.ones(3)*100)
    b,_=acquisition_loss('aug_kd',t,t.clone(),tv,sv,torch.ones(3)*100)
    assert torch.equal(a,b);checks+=1
    # A nonzero teacher shift is compatible with zero RTC loss.
    a,_=acquisition_loss('rtc',t,so,tv,target,torch.ones(3)*100)
    assert float(a)<1e-12;checks+=1
    m=Space(common_module(args.assets),args.assets+'/teacher_medium.pth')
    assert not any(p.requires_grad for p in m.teacher.parameters());checks+=1
    assert m.ae[10].out_channels==256 and m.ae[-1].out_channels==384;checks+=1
    z=torch.randn(1,384,56,56,requires_grad=True)
    ae=torch.randn_like(z,requires_grad=True)
    error=(ae-m.fm(z.detach())).square();q=torch.quantile(error.detach(),.99)
    selected_mean(error,error.detach()>=q).backward()
    assert z.grad is None and ae.grad is not None and next(m.fm.parameters()).grad is not None;checks+=1
    with torch.no_grad():
        inp=torch.randn(1,3,256,256)
        for net in [m.teacher,m.student,m.student_ema,m.ae]:
            assert net(inp).shape==(1,384,56,56);checks+=1
    # Independent source PDN parity against exactly loaded weights.
    ref=common_module(args.assets).get_pdn_medium(384)
    ref.load_state_dict(torch.load(args.assets+'/teacher_medium.pth',weights_only=True))
    with torch.no_grad():assert torch.equal(ref(inp),m.teacher(inp));checks+=1
    print(json.dumps({'status':'PASS','checks':checks,'kind':'CPU formula/gradient/architecture; not official SPACE parity'}))


if __name__=='__main__':main()
