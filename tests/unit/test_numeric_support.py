from ravel_hls.generations.aria.matching import match_hgq_conv_pool_dense


def fixed(width, integer):
    return {"kind": "fixed", "width": width, "integer": integer, "signed": True,
            "rounding": "TRN", "saturation": "WRAP", "saturation_bits": 0}


def chain(score):
    def operation(name, kind, source, shape, numeric=None, parameters=(), **attributes):
        return {"id": name, "kind": kind, "inputs": [source] if source else [], "attributes": attributes,
                "outputs": [{"id": f"{name}:out0", "shape": shape, "numeric_type": numeric or fixed(10, 5)}],
                "parameters": [{"role": role, "shape": size, "numeric_type": fixed(6, 1), "content_sha256": ""}
                               for role, size in parameters]}

    window = {"in_width": 1, "out_width": 1, "stride_height": 2, "stride_width": 1}
    operations = [
        operation("input_0", "input", None, [16, 1, 1]),
        operation("conv2d_0", "conv2d", "input_0:out0", [7, 1, 2], parameters=(("weight", [3, 1, 1, 2]),),
                  in_height=16, out_height=7, n_chan=1, n_filt=2, filt_height=3, filt_width=1, **window),
        operation("relu_0", "relu", "conv2d_0:out0", [7, 1, 2]),
        operation("max_pool2d_0", "max_pool2d", "relu_0:out0", [3, 1, 2],
                  in_height=7, out_height=3, n_filt=2, pool_height=2, pool_width=1, **window),
        operation("reshape_0", "reshape", "max_pool2d_0:out0", [6]),
        operation("dense_0", "dense", "reshape_0:out0", [1], score, n_in=6, n_out=1),
    ]
    return {"schema_version": 1, "inputs": ["input_0:out0"], "outputs": ["dense_0:out0"], "operations": operations}


def provenance(**quantizer):
    contract = {"q_type": "kbi", "rounding": "TRN", "overflow": "WRAP", "heterogeneous_axis": None, **quantizer}
    return {"source_layers": [{"class_name": name, "module": "hgq.layers", "ordinal": index}
                              for index, name in enumerate(("QConv2D", "QDense"))],
            "quantizer_contracts": [contract]}


def test_declared_quantizer_settings_do_not_decide_support():
    family, applicability = match_hgq_conv_pool_dense(chain(fixed(20, 9)), provenance())

    assert family == {"id": "hgq-conv-pool-dense", "version": 1}
    assert applicability == {"status": "applicable", "findings": []}


def test_a_type_that_is_not_fixed_point_is_reported_with_its_operation():
    family, applicability = match_hgq_conv_pool_dense(chain({**fixed(20, 20), "kind": "integer"}), provenance())

    assert family is None
    assert [(item["code"], item["operation_id"]) for item in applicability["findings"]] == [("family.numeric.type", "dense_0")]
