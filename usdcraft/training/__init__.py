# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""Training annotations: the declared operations and functional features a simulation pipeline reads.

The constants here are dependency-free so read-only consumers (the Viewer) can locate and
recognize annotation files without importing the geometry stack.
"""

ANNOTATIONS_FILE = "interaction_annotations.json"
SCHEMA = "usdcraft.training_interactions"
SCHEMA_VERSION = 6
