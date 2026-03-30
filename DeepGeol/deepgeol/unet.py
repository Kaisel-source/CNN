# coding: utf-8 -*-
#
# This file is part of DeepGeol.
#
# DeepGeol is free software: you can redistribute it and/or modify
# it under the terms of the GNU LLesser General Public License as
# published by the Free Software Foundation, either version 3 of the License,
# or (at your option) any later version.
#
# DeepGeol is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with DeepGeol.  If not, see <http://www.gnu.org/licenses/>.

"""
Copyright 2024-2025 Anthony Larcher
"""


__license__ = "LGPL"
__author__ = "Anthony Larcher"
__copyright__ = "Copyright 2024-2025 Anthony Larcher"
__maintainer__ = "Anthony Larcher"
__email__ = "anthony.larcher@univ-lemans.fr"
__status__ = "Production"
__docformat__ = "reS"



import torch

from .unet_parts import DoubleConv
from .unet_parts import Down2C
from .unet_parts import Up2C
from .unet_parts import OutConv



class UNet(torch.nn.Module):
    """
    Flexible implementation of a U-Net architecture

    :param input_channels: int number of input channels, default is 1
    :param hidden_channels: list(int) number of convolution channels across the layers, default is [64, 128, 256, 512, 1024]
    :param n_classes: int number of output channels, default is 1
    :param dropout: bool if True, a dropout layer is added after each DoubleConv block, default is False
    :param batch_norm: bool if True a BatchNorm layer is added after each convolution, 
        in this case the bias of the convolutional layer is turned to False
    :param bilinear: bool
    :param attention: bool if True, adds attention gates
    :param kernel_size: int size of the convolving kernel for DoubleConv blocks, default is 3
    """
    def __init__(self, 
                 input_channels=1,
                 hidden_channels=[64, 128, 256, 512, 1024],
                 n_classes=1, 
                 dropout=False,
                 batch_norm=False,
                 bilinear=True,
                 attention = False,
                 kernel_size=3):
        super().__init__()

        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.n_classes = n_classes
        self.dropout= dropout
        self.batch_norm = batch_norm
        self.bilinear = bilinear
        self.attention = attention
        self.kernel_size = kernel_size


        # Utilisation d'un DoubleConv avant la descente 
        self.inc = DoubleConv(input_channels, hidden_channels[0],dropout = dropout, batch_norm = batch_norm, kernel_size=kernel_size)

        # Configuration des down-block
        self.downs = torch.nn.ModuleList()
        for ind, ch in enumerate(hidden_channels):
            if(hidden_channels[-1] != ch):
                self.downs.append(Down2C(ch, hidden_channels[ind + 1],
                                          dropout = dropout, batch_norm = batch_norm, kernel_size=kernel_size))
        


        # Inversion de l'ordre pour les up-blocks
        up_ch = hidden_channels.copy()
        up_ch.reverse()

        # Configuration des up-blocks et des attentions gates
        self.ups = torch.nn.ModuleList()
        self.atts = torch.nn.ModuleList() 
        for ind, ch in enumerate(up_ch):
            if (up_ch[-1] != ch):
                F_g = ch                  # Canaux du signal de guidage
                F_l = up_ch[ind+1]        # Canaux de la skip connection
                F_int = F_l // 2          # Canaux intermédiaires 
                self.atts.append(AttentionGate(F_g=F_g, F_l=F_l, F_int=F_int))
                self.ups.append(Up2C(ch + up_ch[ind+1], up_ch[ind+1], bilinear=bilinear, kernel_size=kernel_size))


        self.outc = OutConv(hidden_channels[0], n_classes) 
        self.sigmoid = torch.nn.Sigmoid()


    def forward(self, x):
        """
        
        """
        down_outputs = []

        down_outputs.append(self.inc(x))

        # Go down
        for module_down in self.downs:
            down_outputs.append(module_down(down_outputs[-1]))

        # Go up
        ind = -2
        up_output = down_outputs[-1]
        
        for i in range(len(self.ups)):
            module_up = self.ups[i]

            # Applique le modèle d'attention
            if self.attention:
                module_att = self.atts[i]
                skip_connection = module_att(g=up_output, x=down_outputs[ind])
            else:
                skip_connection = down_outputs[ind]
            
            up_output = module_up(up_output, skip_connection)
            ind -= 1
        
        return self.sigmoid(self.outc(up_output))

class AttentionGate(torch.nn.Module):
    """
    Implementation of AttentionGate for U-Net

    :param F_g: int, number of channels in the gating signal (g) coming from the decoder.
    :param F_l: int, number of channels in the local skip connection (x) coming from the encoder.
    :param F_int: int, number of intermediate channels used for the internal transformations 
                  before calculating the attention mask. Usually F_l // 2.
    """
    def __init__(self, F_g, F_l, F_int):
        super().__init__()

        # Transformation du signal de guidage (g)
        self.W_g = torch.nn.Sequential(
            torch.nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            torch.nn.BatchNorm2d(F_int)
        )
        
        # Transformation de la skip-connection
        self.W_x = torch.nn.Sequential(
            torch.nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            torch.nn.BatchNorm2d(F_int)
        )

        # Generation du masque d'attention
        self.psi = torch.nn.Sequential(
            torch.nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            torch.nn.BatchNorm2d(1),
            torch.nn.Sigmoid()
        )
        
        self.relu = torch.nn.ReLU(inplace=False)
        
    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)

        # Alignement des dimension de x et g
        if g1.shape[2:] != x1.shape[2:]:
            g1 = torch.nn.functional.interpolate(g1, size=x1.shape[2:], mode='bilinear', align_corners=False)
        
        psi = self.relu(g1 + x1)

        # Creation du masque d'attention
        attention_weights = self.psi(psi)
       
        return x * attention_weights