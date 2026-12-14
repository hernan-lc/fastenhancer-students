import sys, hashlib
import numpy as np, onnx, onnxruntime as ort
from onnx import helper, TensorProto
path=sys.argv[1]
m=onnx.load(path)
n=next(n for n in m.graph.node if n.op_type=='GRU')
names=[n.input[i] for i in (0,1,2,3,5)]+[n.output[0],n.output[1]]
for name in names:
 m.graph.output.append(helper.make_tensor_value_info(name,TensorProto.FLOAT,None))
opt=ort.SessionOptions(); opt.intra_op_num_threads=1; opt.inter_op_num_threads=1
sess=ort.InferenceSession(m.SerializeToString(),opt,providers=['CPUExecutionProvider'])
rng=np.random.default_rng(123)
feed={i.name:(rng.standard_normal(i.shape).astype(np.float32)*(.03 if i.name=='wav_in' else .1)) for i in sess.get_inputs()}
vals=sess.run(names,feed)
with open('gru.bin','wb') as f:
 for v in vals[:5]: f.write(np.asarray(v,dtype='<f4').tobytes())
np.asarray(vals[5],dtype='<f4').tofile('referencia.bin')
print('SHA256 ONNX:',hashlib.sha256(open(path,'rb').read()).hexdigest())
print('ORT',ort.__version__,'nombres/shapes:',[(n,v.shape) for n,v in zip(names,vals)])
print('Salida GRU y estado final max diff:',np.max(np.abs(vals[5].reshape(-1)-vals[6].reshape(-1))))
