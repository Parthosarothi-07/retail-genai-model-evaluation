| method       | sampler   |   fid_target |   min_nfe_to_reach_target |   ms_per_image_at_that_nfe |
|:-------------|:----------|-------------:|--------------------------:|---------------------------:|
| DDPM         | ddim      |       55.706 |                       100 |                     34.547 |
| DDPM         | ddpm      |       55.706 |                       nan |                    nan     |
| FlowMatching | euler     |       55.706 |                       100 |                     34.21  |
| FlowMatching | heun      |       55.706 |                        99 |                     33.802 |