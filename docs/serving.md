[Graft](../README.md) / [Documentation](../README.md#documentation)

# Serving a model

    ./graft serve start models/my-gguf       # OpenAI-compatible API on http://127.0.0.1:8081/v1
    ./graft serve status                     # address, a curl example
    ./graft serve stop                       # frees the GPU

From your computer, tunnel the port (`ssh -N -L 8081:localhost:8081 <user>@<server>`) and point any OpenAI
client at `http://localhost:8081/v1`. `--lan` listens on the network instead and prints a generated API
key. In the menu: `p` on a GGUF model. It holds GPU memory until stopped, so stop it before training.
