# GemmaAPI-MPS
This is a dropin replacement for MACs (which uses MPS GPU encoders) the file thats in ComfyUI-LTXVideo 
go to https://github.com/Lightricks/ComfyUI-LTXVideo/ and install it in custom_nodes as per usual.
this will give you the gemmaapi node but it will fail gemma_api_conditioning.py needs replacement by the version in this repository 
restart Comfyui and you should now have this version of the node. 
You need to get an API key from LTX of course for it to work but once you do it will return you a conditioning prompt.

Why do you need it? The original version has hard coded cuda calls in it and pytorch freaks out because we have no cuda. 

This is now the hard way to do things i have a new repository called silicon-implants and its the start of a mps node 
pack and the first node is for the Gemma api just pass the manager the git url and it will install silicon-implants. 

This means an upgrade of the LTXV video node pack will not overwrite the MPS version. Now this is an alternative node 
independent of ltxv but constrained by the same licence.  

Now new nodes and upgrades will be done in Silicon-Implants pack. 

Why Silicon-Implants its memorable and Silicon for Apple Silicon and implants as its not a replcement for a node pack
just an augmentation.  I guess it's a name thats not PC if you cant spell and these nodes are not designed for PC's either. 

