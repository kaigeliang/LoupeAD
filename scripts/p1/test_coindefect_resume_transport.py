import hashlib,json,pathlib,shutil,tempfile,threading,http.server,subprocess
src=pathlib.Path(__file__).resolve().parents[2];tmp=pathlib.Path(tempfile.mkdtemp(prefix='luna-resume-test-'));step=1048576;data=bytes(range(256))*4096*11;digest=lambda x:hashlib.sha256(x).hexdigest();count={'requests':0,'forced_short':False}
class Handler(http.server.BaseHTTPRequestHandler):
 def log_message(self,*a):pass
 def do_GET(self):
  lo,hi=map(int,self.headers['Range'][6:].split('-'));out=data[lo:hi+1];self.send_response(206);self.send_header('Content-Range',f'bytes {lo}-{hi}/{len(data)}');self.send_header('Content-Length',str(len(out)));self.end_headers();count['requests']+=1
  if not count['forced_short']:
   count['forced_short']=True;self.wfile.write(out[:5000]);self.wfile.flush();self.close_connection=True
  else:self.wfile.write(out)
server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler);threading.Thread(target=server.serve_forever,daemon=True).start()
try:
 (tmp/'scripts/p1').mkdir(parents=True);(tmp/'research/outputs/coindefect_resume_v1').mkdir(parents=True);(tmp/'runs').mkdir();old=tmp/'old';(old/'chunks').mkdir(parents=True)
 for f in ('common.py','fetch_coindefect_resume_v1.py'):shutil.copyfile(src/'scripts/p1'/f,tmp/'scripts/p1'/f)
 records=[]
 for i in list(range(2))+list(range(3,10)):
  b=data[i*step:(i+1)*step];(old/'chunks'/f'{i:06d}.bin').write_bytes(b);records.append({'index':i,'bytes':len(b),'sha256':digest(b)})
 b2=data[2*step:2*step+1026672];b10=data[10*step:10*step+1019548];(old/'chunks/000002.partial').write_bytes(b2);(old/'chunks/000010.partial').write_bytes(b10);tail=tmp/'tail';tail.write_bytes(data[2*step+1026672:3*step]);(old/'failure.json').write_text(json.dumps({'records':records}))
 plan={'fetcher_sha256':digest((tmp/'scripts/p1/fetch_coindefect_resume_v1.py').read_bytes()),'previous_failure_sha256':digest((old/'failure.json').read_bytes()),'tail_sha256':digest(tail.read_bytes()),'partial_sha256':{'2':digest(b2),'10':digest(b10)},'expected_bytes':len(data),'chunk_bytes':step,'publisher_md5':hashlib.md5(data).hexdigest(),'file_url':f'http://127.0.0.1:{server.server_port}/file','segment_bytes':262144,'segment_seconds_cap':10,'wall_seconds_cap':30,'workers':4,'max_short_resumptions_per_chunk':4};(tmp/'research/outputs/coindefect_resume_v1/protocol.json').write_text(json.dumps(plan))
 result=subprocess.run(['python3',str(tmp/'scripts/p1/fetch_coindefect_resume_v1.py'),'--output',str(tmp/'runs/out'),'--previous',str(old),'--tail',str(tail)],capture_output=True,text=True,timeout=30);print(result.stdout,result.stderr);assert result.returncode==0;receipt=json.loads((tmp/'runs/out/receipt.json').read_text());assert receipt['status']=='DOWNLOADED_VERIFIED' and receipt['local_sha256']==digest(data) and count['forced_short'] and any(x.get('short_resumptions',0)>0 for x in receipt['chunks']);assert (tmp/'runs/out/manufacturing.zip').read_bytes()==data;print('SYNTHETIC_TRANSPORT_TEST_OK',count)
finally:server.shutdown();shutil.rmtree(tmp)
