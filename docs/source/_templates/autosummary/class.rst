{{ fullname | escape | underline}}

.. currentmodule:: {{ module }}

.. autoclass:: {{ objname }}
   :members:
   :undoc-members:
{% if not fullname.startswith("spd_learn.functional.") %}
   :show-inheritance:
{% endif %}
   :exclude-members: training, dump_patches, call_super_init, T_destination
