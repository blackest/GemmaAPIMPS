# GemmaAPI-MPS
This is a dropin replacement for MACs (which uses MPS GPU encoders) the file thats in ComfyUI-LTXVideo 
go to https://github.com/Lightricks/ComfyUI-LTXVideo/ and install it in custom_nodes as per usual.
this will give you the gemmaapi node but it will fail gemma_api_conditioning.py needs replacement by the version in this repository 
restart Comfyui and you should now have this version of the node. 
You need to get an API key from LTX of course for it to work but once you do it will return you a conditioning prompt.

Why do you need it? The original version has hard coded cuda calls in it and pytorch freaks out because we have no cuda. 
