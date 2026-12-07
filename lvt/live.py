"""Local PT / ONNX detection preview. Capture is opened only by an explicit test job."""
from pathlib import Path
import ast, json, math, os, time
from .core import UserError, read, write, now, sha, retry_file_operation

def ordered_names(value):
    if isinstance(value, str):
        try: value=json.loads(value)
        except json.JSONDecodeError: value=ast.literal_eval(value)
    if isinstance(value, list):
        names=value
    elif isinstance(value, dict):
        names=[value[str(i)] if str(i) in value else value[i] for i in range(len(value))]
    else:
        raise UserError("Model metadata must contain ordered class names.")
    if not names or any(not isinstance(v,str) or not v.strip() for v in names):
        raise UserError("The model has empty/invalid class names.")
    return names

def nms(boxes, scores, classes, threshold=.45, limit=300):
    """Class-aware NMS on original-image pixel boxes."""
    import numpy as np
    keep=[];order=np.argsort(scores)[::-1]
    while order.size and len(keep)<limit:
        i=int(order[0]);keep.append(i)
        if len(order)==1:break
        rest=order[1:]
        lt=np.maximum(boxes[i,:2],boxes[rest,:2])
        rb=np.minimum(boxes[i,2:],boxes[rest,2:])
        area=np.prod(np.maximum(0,rb-lt),axis=1)
        size=np.prod(np.maximum(0,boxes[rest,2:]-boxes[rest,:2]),axis=1)
        own=np.prod(np.maximum(0,boxes[i,2:]-boxes[i,:2]))
        iou=area/np.maximum(own+size-area,1e-10)
        order=rest[(iou<=threshold)|(classes[rest]!=classes[i])]
    return sorted(keep,key=lambda i:float(scores[i]),reverse=True)[:limit]

def letterbox(frame, width, height):
    import cv2, numpy as np
    h,w=frame.shape[:2]
    ratio=min(width/w,height/h)
    nw,nh=max(1,round(w*ratio)),max(1,round(h*ratio))
    left,top=(width-nw)//2,(height-nh)//2
    padded=np.full((height,width,3),114,dtype=np.uint8)
    padded[top:top+nh,left:left+nw]=cv2.resize(frame,(nw,nh))
    tensor=np.ascontiguousarray(padded[:,:,::-1].transpose(2,0,1)[None],dtype=np.float32)/255
    return tensor,(nw/w,nh/h,left,top)

def decode(raw, names, transform, image_shape, confidence=.35, iou=.45, selected=()):
    import numpy as np
    if not 0<=confidence<=1 or not 0<=iou<=1:raise UserError("Confidence/IoU must be between zero and one.")
    raw=np.asarray(raw)
    c=len(names)
    if raw.ndim!=3 or raw.shape[0]!=1:
        raise UserError("Expected a batch-1 standard YOLO detection output.")
    if raw.shape[1]==4+c:
        predictions=raw[0].T
    elif raw.shape[2]==4+c:
        predictions=raw[0]
    else:
        raise UserError("Unsupported ONNX layout. Expected four box values followed by class scores; no embedded NMS/objectness.")
    finite=np.isfinite(predictions).all(axis=1)
    predictions=predictions[finite]
    if not len(predictions):return []
    cls=predictions[:,4:].argmax(axis=1)
    scores=predictions[np.arange(len(predictions)),cls+4]
    mask=scores>=confidence
    if selected:
        mask &= np.isin(cls,[i for i,n in enumerate(names) if n in selected])
    predictions,cls,scores=predictions[mask],cls[mask],scores[mask]
    if not len(predictions):return []
    order=np.argsort(scores)[::-1][:3000]
    predictions,cls,scores=predictions[order],cls[order],scores[order]
    boxes=np.empty((len(predictions),4),dtype=np.float32)
    boxes[:,:2]=predictions[:,:2]-predictions[:,2:4]/2
    boxes[:,2:]=predictions[:,:2]+predictions[:,2:4]/2
    sx,sy,left,top=transform
    boxes[:,[0,2]]=(boxes[:,[0,2]]-left)/sx
    boxes[:,[1,3]]=(boxes[:,[1,3]]-top)/sy
    h,w=image_shape[:2]
    boxes[:,[0,2]]=np.clip(boxes[:,[0,2]],0,w)
    boxes[:,[1,3]]=np.clip(boxes[:,[1,3]],0,h)
    valid=(boxes[:,2]>boxes[:,0])&(boxes[:,3]>boxes[:,1])
    boxes,cls,scores=boxes[valid],cls[valid],scores[valid]
    return [{"class":int(cls[i]),"label":names[int(cls[i])],"confidence":float(scores[i]),
             "xyxy":[float(v) for v in boxes[i]]} for i in nms(boxes,scores,cls,iou)]

class Detector:
    def __init__(self, path, contract_path="", device="cpu", engine="ONNX Runtime"):
        self.path=Path(path)
        if not self.path.is_file():raise UserError("Select an existing PT or ONNX model.")
        self.kind=self.path.suffix.lower()
        self.device=device
        self.engine=engine
        self.size=(512,512)
        self.model=None
        if self.kind==".pt":
            from .worker import load_model
            self.model=load_model(path)
            self.names=ordered_names(self.model.names)
        elif self.kind==".onnx":
            import onnxruntime as ort
            self.session=ort.InferenceSession(str(path),providers=["CPUExecutionProvider"])
            inputs=self.session.get_inputs()
            if len(inputs)!=1 or inputs[0].type!="tensor(float)":
                raise UserError("ONNX preview currently requires one RGB float32 NCHW input.")
            shape=inputs[0].shape
            if len(shape)!=4 or shape[0]!=1 or shape[1]!=3 or not all(isinstance(v,int) and v>0 for v in shape[2:]):
                raise UserError("ONNX preview requires a static batch-1, three-channel NCHW image input.")
            if max(shape[2:])>4096:raise UserError("ONNX input is too large for this preview profile.")
            self.size=(shape[3],shape[2])
            metadata=self.session.get_modelmeta().custom_metadata_map
            contract={}
            if contract_path:
                contract=read(contract_path)
                if not isinstance(contract,dict):raise UserError("The selected contract does not exist or is invalid.")
            elif self.path.with_suffix(".json").is_file():
                contract=read(self.path.with_suffix(".json"))
            elif metadata.get("local_vision_trainer.contract"):
                contract=json.loads(metadata["local_vision_trainer.contract"])
            if contract:
                if contract.get("sha256") and sha(path)!=contract["sha256"]:
                    raise UserError("ONNX checksum does not match its companion contract.")
                inp=contract.get("input",{})
                if inp.get("color")!="RGB" or inp.get("normalization")!="divide by 255" or "114" not in inp.get("resize",""):
                    raise UserError("This ONNX contract uses unsupported preprocessing.")
                if inp.get("shape")!=shape or contract.get("embedded_nms"):
                    raise UserError("Contract input shape or embedded-NMS setting is incompatible.")
                self.names=ordered_names(contract["classes"])
            elif metadata.get("names"):
                # Explicitly limited to Ultralytics standard detection exports.
                description=metadata.get("description","").lower()
                if "yolo11" not in description and "yolov8" not in description:
                    raise UserError("ONNX preprocessing/decoder is not identified. Select a matching standard-detection JSON contract.")
                self.names=ordered_names(metadata["names"])
            else:
                raise UserError("ONNX label/preprocessing metadata is missing. Select its matching model JSON contract.")
            if engine=="OpenCV":
                import cv2
                self.cvnet=cv2.dnn.readNetFromONNX(str(path))
            elif engine!="ONNX Runtime":
                raise UserError("Choose ONNX Runtime or OpenCV for ONNX testing.")
        else:
            raise UserError("Live testing supports trained .pt and standard detection .onnx files.")

    def predict(self,frame,confidence=.35,iou=.45,selected=()):
        if self.kind==".pt":
            result=self.model.predict(frame,device=self.device,imgsz=512,conf=confidence,
                                      iou=iou,verbose=False)[0]
            rows=[]
            for box in result.boxes:
                cls=int(box.cls);label=self.names[cls]
                if not selected or label in selected:
                    rows.append({"class":cls,"label":label,"confidence":float(box.conf),
                                 "xyxy":[float(v) for v in box.xyxy[0].tolist()]})
            return rows
        tensor,transform=letterbox(frame,*self.size)
        if self.engine=="OpenCV":
            self.cvnet.setInput(tensor)
            raw=self.cvnet.forward()
        else:
            raw=self.session.run(None,{self.session.get_inputs()[0].name:tensor})[0]
        return decode(raw,self.names,transform,frame.shape,confidence,iou,selected)

def render(frame,detections):
    import cv2
    preview=frame.copy()
    palette=[(170,105,45),(65,140,70),(70,100,195),(165,80,155)]
    for row in detections:
        x1,y1,x2,y2=map(lambda v:int(round(v)),row["xyxy"])
        color=palette[row["class"]%len(palette)]
        cv2.rectangle(preview,(x1,y1),(x2,y2),color,2)
        text=f'{row["label"]} {row["confidence"]:.2f}'
        cv2.putText(preview,text,(x1,max(18,y1-7)),cv2.FONT_HERSHEY_SIMPLEX,.58,color,2,cv2.LINE_AA)
    return preview

def run_test(cfg):
    import cv2
    jobs=Path(cfg["jobs_folder"]);identifier=cfg["job_id"]
    preview=jobs/(identifier+".preview.jpg")
    state_file=jobs/(identifier+".preview.json")
    stop_file=jobs/(identifier+".stop")
    control_file=jobs/(identifier+".controls")
    if stop_file.exists():
        stop_file.unlink(missing_ok=True)
        return {"frames":0,"message":"Preview stopped before opening a capture device."}
    model=Detector(cfg["model"],cfg.get("contract",""),cfg.get("device","cpu"),cfg.get("engine","ONNX Runtime"))
    source_type=cfg.get("source_type","camera")
    capture=None;frames=0;started=time.monotonic()
    try:
        if stop_file.exists():
            return {"frames":0,"message":"Preview stopped before opening a capture device."}
        if source_type=="image":
            frame=cv2.imread(cfg["source"])
            if frame is None:raise UserError("Could not decode the selected test image.")
        elif source_type=="video":
            capture=cv2.VideoCapture(cfg["source"])
        elif source_type=="camera":
            api={"Auto":cv2.CAP_ANY,"DirectShow":cv2.CAP_DSHOW,"Media Foundation":cv2.CAP_MSMF}.get(cfg.get("camera_api","Auto"))
            if api is None:raise UserError("Unknown camera backend.")
            capture=cv2.VideoCapture(int(cfg["source"]),api)
            if capture.isOpened():
                capture.set(cv2.CAP_PROP_FRAME_WIDTH,640)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
        else:raise UserError("Unknown preview source type.")
        if capture is not None and not capture.isOpened():
            if source_type=="video":
                raise UserError("The video could not open. Check that the file is locally available and its codec is supported.")
            raise UserError("The camera/video could not open. Check its index, another app using it, connection and Windows camera permissions.")
        while not stop_file.exists():
            if capture is not None:
                ok,frame=capture.read()
                if not ok:
                    if source_type=="video" and frames:break
                    if source_type=="video":raise UserError("The selected video could not deliver a decodable frame. Check the file and codec.")
                    raise UserError("The camera stopped delivering frames. Reconnect it or choose another camera/backend.")
            control=read(control_file,{})
            confidence=float(control.get("confidence",cfg.get("confidence",.35)))
            iou=float(control.get("iou",cfg.get("iou",.45)))
            selected=[n.strip() for n in control.get("classes",cfg.get("classes","")).split(",") if n.strip()]
            unknown=set(selected)-set(model.names)
            if unknown:raise UserError("Unknown class filter: "+", ".join(sorted(unknown)))
            before=time.perf_counter()
            detections=model.predict(frame,confidence,iou,selected)
            duration=(time.perf_counter()-before)*1000
            drawn=render(frame,detections)
            # Bound preview bandwidth; coordinates/detections are original-frame pixels.
            h,w=drawn.shape[:2]
            factor=min(1,1100/max(w,h))
            if factor<1:drawn=cv2.resize(drawn,(round(w*factor),round(h*factor)))
            ok,encoded=cv2.imencode(".jpg",drawn)
            if not ok:raise UserError("Preview encoding failed.")
            staged=preview.with_suffix(".tmp")
            staged.write_bytes(encoded.tobytes())
            retry_file_operation(os.replace,staged,preview)
            frames+=1
            write(state_file,{"job_id":identifier,"frame":frames,"time":now(),"detections":detections,
                  "inference_ms":duration,"fps":frames/max(.001,time.monotonic()-started),
                  "width":w,"height":h,"labels":model.names,"source_type":source_type})
            if frames==1 or frames%60==0:
                print(f"Preview frame {frames}; {len(detections)} detections; {duration:.1f} ms",flush=True)
            if source_type=="image":
                break
            if cfg.get("max_frames") and frames>=int(cfg["max_frames"]):break
            time.sleep(.01)
        return {"frames":frames,"source_type":source_type,"model":cfg["model"],
                "message":"Local inference test finished; camera resources released.",
                "accuracy":"Live detections and confidence scores are not a measured accuracy result."}
    finally:
        if capture is not None:capture.release()
        # Still-image previews remain for inspection, camera/video frames do not.
        if source_type!="image":retry_file_operation(preview.unlink,missing_ok=True)
        retry_file_operation(stop_file.unlink,missing_ok=True)

