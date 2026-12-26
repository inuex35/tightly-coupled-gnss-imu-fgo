"""Condition manifold targets in the tangent space used by GTSAM's marginals."""

import gtsam
import numpy as np


class ManifoldAmbiguityConditioner:
    """Share one linearization and its tangent coordinates across AR attempts."""

    def __init__(self, graph: gtsam.AmbiguityGraph, source, values: gtsam.Values, target_keys):
        self.graph = graph
        self.targets = list(target_keys)
        if not self.targets or len(set(self.targets)) != len(self.targets):
            raise ValueError("AR requires distinct, nonempty target keys")

        if isinstance(source, gtsam.ISAM2):
            self.isam = source
            self.base = source.getLinearizationPoint()
            self.delta = source.getDelta()
        else:
            # Linearize with the original manifold values. Only the AR query
            # below can use Euclidean vectors in place of manifold targets.
            self.isam = gtsam.ISAM2()
            self.isam.update(source, values)
            self.base = values
            self.delta = values.zeroVectors()

        self.float_values = gtsam.Values()
        for edge in graph.edges():
            self.float_values.insert(edge.key, values.atDouble(edge.key))

        # A zero target makes GTSAM's conditional mean a tangent correction.
        # An edge that is itself a target must keep its float ambiguity.
        self.origins = []
        for key in self.targets:
            if self.float_values.exists(key):
                origin = np.array([values.atDouble(key)])
            else:
                origin = np.zeros_like(self.delta.at(key))
                self.float_values.insert(key, origin)
            self.origins.append(origin)

    def resolve(self):
        return self.graph.resolve(self.isam, self.float_values, self.targets, True,
                                  gtsam.LatticeReduction.MLAMBDA)

    def resolve_partial(self, params):
        return self.graph.resolvePartial(self.isam, self.float_values, self.targets, params)

    def resolve_hybrid(self, k_best):
        return self.graph.resolveHybrid(self.isam, self.float_values, self.targets, k_best,
                                        gtsam.LatticeReduction.MLAMBDA)

    def retract(self, target_state):
        """Add the correction to the current delta before a single retraction."""
        steps = gtsam.VectorValues()
        offset = 0
        for key, origin in zip(self.targets, self.origins, strict=True):
            end = offset + len(origin)
            correction = target_state[offset:end] - origin
            steps.insert(key, self.delta.at(key) + correction)
            offset = end
        return self.base.retract(steps)
