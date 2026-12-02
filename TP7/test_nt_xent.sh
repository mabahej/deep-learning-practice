python - <<'EOF'
import math, torch
from losses import nt_xent
torch.manual_seed(0)
z = torch.randn(256, 128)
print("deux vues identiques   :", nt_xent(z, z).item())
print("vues indépendantes     :", nt_xent(z, torch.randn(256, 128)).item())
print("toutes égales          :", nt_xent(torch.ones(256, 128), torch.ones(256, 128)).item(),
      "| log(2N-1) =", math.log(511))
EOF
