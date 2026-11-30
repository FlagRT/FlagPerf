"""Read compatibility for monitor receipts and metric descriptors."""


def device_identity(value):
    """Early NVML-compat receipts could mark an unresolved registration available."""
    if value.get('status') == 'available' and not value.get('entity'):
        return dict(value, status='unknown', reason=value.get('reason') or 'physical device entity unavailable')
    return value


def descriptor(value):
    result = dict(value)
    if 'roles' not in result:
        name = result['name']
        roles = []
        if result.get('busy_indicator') or name in (
                'nvidia.gpu.activity', 'ascend.aicore.activity', 'ascend.npu.activity'):
            roles.append('activity')
        legacy = {'nvidia.violation.power': 'restriction.cumulative.power',
                  'nvidia.violation.thermal': 'restriction.cumulative.thermal',
                  'power.draw': 'power', 'temperature.chip': 'temperature'}
        if name in legacy:
            roles.append(legacy[name])
        result.update(roles=roles, adapter='t15-descriptor/1')
    return result
